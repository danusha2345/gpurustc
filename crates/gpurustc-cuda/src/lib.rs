//! Zero-dependency dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) and
//! AMD HIP runtime (`amdhip64_6.dll` / `amdhip64.dll` / `libamdhip64.so`) runner
//! for `gpurustc_kernels.fatbin`, `gpurustc_kernels.ptx`, and `gpurustc_kernels.hsaco`.
//! Works identically on Native NVIDIA, GCL6, and AMD ROCm / HIP drivers.

#[cfg(unix)]
mod unix_loader;
pub mod ram_budget;

use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::path::Path;
use gpurustc_ir::{CodegenFuncMeta, CodegenResult, MirFuncHeader, MirInst, MirModule, TargetAbi};

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;

const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;

/// Requested GPU runtime vendor preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuBackend {
    /// Prefer NVIDIA CUDA if available, otherwise fall back to AMD HIP.
    Auto,
    /// Require NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`).
    Cuda,
    /// Require AMD HIP (`amdhip64_6.dll` / `amdhip64.dll` / `libamdhip64.so`).
    Hip,
}

impl GpuBackend {
    /// Parse a backend string (`"auto"|"gpu"`, `"cuda"|"nvidia"`, `"hip"|"amd"|"rocm"`).
    pub fn parse(s: &str) -> Result<Self, String> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "" | "auto" | "gpu" => Ok(Self::Auto),
            "cuda" | "nvidia" => Ok(Self::Cuda),
            "hip" | "amd" | "rocm" => Ok(Self::Hip),
            other => Err(format!(
                "invalid GPU backend {other:?} (expected auto, cuda, or hip)"
            )),
        }
    }
}

/// Active GPU runtime vendor bound to a `GpuCompilerContext` / `GpuCompilerPool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveGpuBackend {
    Cuda,
    Hip,
}

impl ActiveGpuBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::Hip => "AMD HIP",
        }
    }

    pub fn driver_lib_name(self) -> &'static str {
        match (self, cfg!(windows)) {
            (Self::Cuda, true) => "nvcuda.dll",
            (Self::Cuda, false) => "libcuda.so.1",
            (Self::Hip, true) => "amdhip64_6.dll / amdhip64.dll",
            (Self::Hip, false) => "libamdhip64.so",
        }
    }
}

/// Check whether `kernel_bytes` (or its file extension) represents a precompiled binary
/// kernel bundle (CUDA `.fatbin`/`.cubin`, AMD HIP `.hsaco`/`.co`/`.hipfb`, Clang offload
/// bundle, or raw ELF) rather than NUL-terminated text PTX.
pub(crate) fn is_binary_kernel_module(kernel_path: &Path, kernel_bytes: &[u8]) -> bool {
    let ext_is_binary = kernel_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            matches!(
                e.to_ascii_lowercase().as_str(),
                "fatbin" | "cubin" | "hsaco" | "co" | "hipfb"
            )
        })
        .unwrap_or(false);
    ext_is_binary
        || kernel_bytes.starts_with(&[0x50, 0xED, 0x55, 0xBA]) // CUDA fatbin magic (0xBA55ED50 LE)
        || kernel_bytes.starts_with(&[0x7F, b'E', b'L', b'F']) // ELF cubin / HSACO
        || kernel_bytes.starts_with(b"__CLANG_OFFLOAD_BUNDLE__") // HIP fatbin / offload bundle
        || kernel_bytes.starts_with(b"CCOB") // Compressed Clang offload bundle
}

#[cfg(windows)]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h: *mut c_void, name: *const c_char) -> *mut c_void;
}

struct CudaApi {
    #[cfg(unix)]
    _lib: unix_loader::DynLib,
    cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    cu_ctx_create: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    cu_module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_mem_get_info: Option<unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult>,
    cu_mem_host_alloc: Option<unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult>,
    cu_mem_free_host: Option<unsafe extern "C" fn(*mut c_void) -> CuResult>,
    cu_mem_host_register: Option<unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CuResult>,
    cu_mem_host_unregister: Option<unsafe extern "C" fn(*mut c_void) -> CuResult>,
    cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cu_memcpy_htod_async: Option<unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, *mut c_void) -> CuResult>,
    cu_memcpy_dtoh_async: Option<unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, *mut c_void) -> CuResult>,
    cu_memset_d8_async: Option<unsafe extern "C" fn(CuDevicePtr, u8, usize, *mut c_void) -> CuResult>,
    cu_stream_create: Option<unsafe extern "C" fn(*mut *mut c_void, c_uint) -> CuResult>,
    cu_stream_destroy: Option<unsafe extern "C" fn(*mut c_void) -> CuResult>,
    cu_stream_synchronize: Option<unsafe extern "C" fn(*mut c_void) -> CuResult>,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void
    ) -> CuResult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
}

/// ABI-stable AMD HIP runtime API table (avoids `hipGetDeviceProperties` whose
/// `hipDeviceProp_t` struct layout changes across ROCm 5/6/7 releases, and avoids
/// deprecated `hipCtxCreate`).
struct HipApi {
    #[cfg(unix)]
    _lib: unix_loader::DynLib,
    hip_init: unsafe extern "C" fn(c_uint) -> c_int,
    hip_get_device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    hip_device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int,
    hip_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int,
    hip_set_device: unsafe extern "C" fn(c_int) -> c_int,
    hip_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> c_int,
    hip_module_unload: unsafe extern "C" fn(CuModule) -> c_int,
    hip_module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> c_int,
    hip_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    hip_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    hip_mem_get_info: Option<unsafe extern "C" fn(*mut usize, *mut usize) -> c_int>,
    hip_host_malloc: Option<unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int>,
    hip_host_free: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    hip_host_register: Option<unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int>,
    hip_host_unregister: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    hip_memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
    hip_memcpy_async: Option<unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int>,
    hip_memset_async: Option<unsafe extern "C" fn(*mut c_void, c_int, usize, *mut c_void) -> c_int>,
    hip_stream_create: Option<unsafe extern "C" fn(*mut *mut c_void) -> c_int>,
    hip_stream_destroy: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    hip_stream_synchronize: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    hip_module_launch_kernel: unsafe extern "C" fn(
        CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void
    ) -> c_int,
    hip_device_synchronize: unsafe extern "C" fn() -> c_int,
    hip_get_error_string: Option<unsafe extern "C" fn(c_int) -> *const c_char>,
}

impl HipApi {
    fn fmt_rc(&self, rc: c_int) -> String {
        if let Some(f) = self.hip_get_error_string {
            let p = unsafe { f(rc) };
            if !p.is_null() {
                let s = unsafe { CStr::from_ptr(p).to_string_lossy() };
                return format!("rc={rc} ({s})");
            }
        }
        format!("rc={rc}")
    }
}

enum GpuApi {
    Cuda(CudaApi),
    Hip(HipApi),
}

impl GpuApi {
    #[inline]
    fn active_backend(&self) -> ActiveGpuBackend {
        match self {
            Self::Cuda(_) => ActiveGpuBackend::Cuda,
            Self::Hip(_) => ActiveGpuBackend::Hip,
        }
    }

    #[inline]
    fn fmt_rc(&self, rc: c_int) -> String {
        match self {
            Self::Cuda(_) => format!("rc={rc}"),
            Self::Hip(hip) => hip.fmt_rc(rc),
        }
    }

    #[inline]
    fn bind_device(&self, ctx: CuContext, device_index: i32) -> Result<(), String> {
        match self {
            Self::Cuda(api) => {
                let rc = unsafe { (api.cu_ctx_set_current)(ctx) };
                if rc != 0 {
                    return Err(format!(
                        "cuCtxSetCurrent(device {device_index}) failed (rc={rc})"
                    ));
                }
                Ok(())
            }
            Self::Hip(api) => {
                let rc = unsafe { (api.hip_set_device)(device_index) };
                if rc != 0 {
                    return Err(format!(
                        "hipSetDevice({device_index}) failed ({})",
                        api.fmt_rc(rc)
                    ));
                }
                Ok(())
            }
        }
    }

    #[inline]
    unsafe fn mem_alloc(&self, bytes: usize) -> Result<CuDevicePtr, String> {
        match self {
            Self::Cuda(api) => {
                let mut d_ptr: CuDevicePtr = 0;
                let rc = unsafe { (api.cu_mem_alloc)(&mut d_ptr, bytes) };
                if rc != 0 {
                    Err(format!("cuMemAlloc({bytes}) failed rc={rc}"))
                } else {
                    Ok(d_ptr)
                }
            }
            Self::Hip(api) => {
                let mut raw: *mut c_void = core::ptr::null_mut();
                let rc = unsafe { (api.hip_malloc)(&mut raw, bytes) };
                if rc != 0 {
                    Err(format!("hipMalloc({bytes}) failed {}", api.fmt_rc(rc)))
                } else {
                    Ok(raw as usize as CuDevicePtr)
                }
            }
        }
    }

    #[inline]
    unsafe fn mem_get_info(&self) -> Option<(usize, usize)> {
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        match self {
            Self::Cuda(api) => {
                let f = api.cu_mem_get_info?;
                if unsafe { f(&mut free_b, &mut total_b) } == 0 && total_b > 0 {
                    Some((free_b, total_b))
                } else {
                    None
                }
            }
            Self::Hip(api) => {
                let f = api.hip_mem_get_info?;
                if unsafe { f(&mut free_b, &mut total_b) } == 0 && total_b > 0 {
                    Some((free_b, total_b))
                } else {
                    None
                }
            }
        }
    }

    #[inline]
    unsafe fn host_register(&self, ptr: *mut c_void, bytes: usize) -> bool {
        if ptr.is_null() || bytes == 0 {
            return false;
        }
        match self {
            Self::Cuda(api) => {
                let Some(f) = api.cu_mem_host_register else {
                    return false;
                };
                unsafe { f(ptr, bytes, 0) == 0 }
            }
            Self::Hip(api) => {
                let Some(f) = api.hip_host_register else {
                    return false;
                };
                unsafe { f(ptr, bytes, 0) == 0 }
            }
        }
    }

    #[inline]
    unsafe fn host_unregister(&self, ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        match self {
            Self::Cuda(api) => {
                if let Some(f) = api.cu_mem_host_unregister {
                    let _ = unsafe { f(ptr) };
                }
            }
            Self::Hip(api) => {
                if let Some(f) = api.hip_host_unregister {
                    let _ = unsafe { f(ptr) };
                }
            }
        }
    }

    #[inline]
    unsafe fn host_alloc_pinned(&self, bytes: usize) -> Option<usize> {
        match self {
            Self::Cuda(api) => {
                let f = api.cu_mem_host_alloc?;
                let mut raw: *mut c_void = core::ptr::null_mut();
                let rc = unsafe { f(&mut raw, bytes, 0) };
                if rc == 0 && !raw.is_null() {
                    Some(raw as usize)
                } else {
                    None
                }
            }
            Self::Hip(api) => {
                let f = api.hip_host_malloc?;
                let mut raw: *mut c_void = core::ptr::null_mut();
                let rc = unsafe { f(&mut raw, bytes, 0) };
                if rc == 0 && !raw.is_null() {
                    Some(raw as usize)
                } else {
                    None
                }
            }
        }
    }

    #[inline]
    unsafe fn host_free_pinned(&self, ptr: usize) {
        if ptr == 0 {
            return;
        }
        match self {
            Self::Cuda(api) => {
                if let Some(f) = api.cu_mem_free_host {
                    let _ = unsafe { f(ptr as *mut c_void) };
                }
            }
            Self::Hip(api) => {
                if let Some(f) = api.hip_host_free {
                    let _ = unsafe { f(ptr as *mut c_void) };
                }
            }
        }
    }

    #[inline]
    unsafe fn stream_create(&self) -> *mut c_void {
        match self {
            Self::Cuda(api) => {
                if let Some(f) = api.cu_stream_create {
                    let mut st: *mut c_void = core::ptr::null_mut();
                    if unsafe { f(&mut st, 1 /* CU_STREAM_NON_BLOCKING */) } == 0 && !st.is_null() {
                        return st;
                    }
                }
                core::ptr::null_mut()
            }
            Self::Hip(api) => {
                if let Some(f) = api.hip_stream_create {
                    let mut st: *mut c_void = core::ptr::null_mut();
                    if unsafe { f(&mut st) } == 0 && !st.is_null() {
                        return st;
                    }
                }
                core::ptr::null_mut()
            }
        }
    }

    #[inline]
    unsafe fn stream_destroy(&self, stream: *mut c_void) {
        if stream.is_null() {
            return;
        }
        match self {
            Self::Cuda(api) => {
                if let Some(f) = api.cu_stream_destroy {
                    let _ = unsafe { f(stream) };
                }
            }
            Self::Hip(api) => {
                if let Some(f) = api.hip_stream_destroy {
                    let _ = unsafe { f(stream) };
                }
            }
        }
    }

    #[inline]
    unsafe fn stream_synchronize(&self, stream: *mut c_void) -> Result<(), String> {
        if stream.is_null() {
            return unsafe { self.synchronize() };
        }
        match self {
            Self::Cuda(api) => {
                if let Some(f) = api.cu_stream_synchronize {
                    let rc = unsafe { f(stream) };
                    if rc != 0 {
                        Err(format!("cuStreamSynchronize failed rc={rc}"))
                    } else {
                        Ok(())
                    }
                } else {
                    unsafe { self.synchronize() }
                }
            }
            Self::Hip(api) => {
                if let Some(f) = api.hip_stream_synchronize {
                    let rc = unsafe { f(stream) };
                    if rc != 0 {
                        Err(format!("hipStreamSynchronize failed {}", api.fmt_rc(rc)))
                    } else {
                        Ok(())
                    }
                } else {
                    unsafe { self.synchronize() }
                }
            }
        }
    }

    #[inline]
    unsafe fn memcpy_htod_async(
        &self,
        dst: CuDevicePtr,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if !stream.is_null() {
            match self {
                Self::Cuda(api) => {
                    if let Some(f) = api.cu_memcpy_htod_async {
                        let rc = unsafe { f(dst, src, bytes, stream) };
                        return if rc != 0 {
                            Err(format!("cuMemcpyHtoDAsync failed rc={rc}"))
                        } else {
                            Ok(())
                        };
                    }
                }
                Self::Hip(api) => {
                    if let Some(f) = api.hip_memcpy_async {
                        let rc = unsafe {
                            f(dst as usize as *mut c_void, src, bytes, HIP_MEMCPY_HOST_TO_DEVICE, stream)
                        };
                        return if rc != 0 {
                            Err(format!("hipMemcpyAsync(H2D) failed {}", api.fmt_rc(rc)))
                        } else {
                            Ok(())
                        };
                    }
                }
            }
        }
        unsafe { self.memcpy_htod(dst, src, bytes) }
    }

    #[inline]
    unsafe fn memcpy_dtoh_async(
        &self,
        dst: *mut c_void,
        src: CuDevicePtr,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if !stream.is_null() {
            match self {
                Self::Cuda(api) => {
                    if let Some(f) = api.cu_memcpy_dtoh_async {
                        let rc = unsafe { f(dst, src, bytes, stream) };
                        return if rc != 0 {
                            Err(format!("cuMemcpyDtoHAsync failed rc={rc}"))
                        } else {
                            Ok(())
                        };
                    }
                }
                Self::Hip(api) => {
                    if let Some(f) = api.hip_memcpy_async {
                        let rc = unsafe {
                            f(dst, src as usize as *const c_void, bytes, HIP_MEMCPY_DEVICE_TO_HOST, stream)
                        };
                        return if rc != 0 {
                            Err(format!("hipMemcpyAsync(D2H) failed {}", api.fmt_rc(rc)))
                        } else {
                            Ok(())
                        };
                    }
                }
            }
        }
        unsafe { self.memcpy_dtoh(dst, src, bytes) }
    }

    #[inline]
    unsafe fn memset_zero_async(
        &self,
        dst: CuDevicePtr,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if !stream.is_null() {
            match self {
                Self::Cuda(api) => {
                    if let Some(f) = api.cu_memset_d8_async {
                        let rc = unsafe { f(dst, 0, bytes, stream) };
                        return if rc != 0 {
                            Err(format!("cuMemsetD8Async failed rc={rc}"))
                        } else {
                            Ok(())
                        };
                    }
                }
                Self::Hip(api) => {
                    if let Some(f) = api.hip_memset_async {
                        let rc = unsafe { f(dst as usize as *mut c_void, 0, bytes, stream) };
                        return if rc != 0 {
                            Err(format!("hipMemsetAsync failed {}", api.fmt_rc(rc)))
                        } else {
                            Ok(())
                        };
                    }
                }
            }
        }
        let zeros = vec![0u8; bytes];
        unsafe { self.memcpy_htod(dst, zeros.as_ptr() as *const c_void, bytes) }
    }

    #[inline]
    unsafe fn mem_free(&self, d_ptr: CuDevicePtr) {
        match self {
            Self::Cuda(api) => {
                let _ = unsafe { (api.cu_mem_free)(d_ptr) };
            }
            Self::Hip(api) => {
                let _ = unsafe { (api.hip_free)(d_ptr as usize as *mut c_void) };
            }
        }
    }

    #[inline]
    unsafe fn memcpy_htod(&self, dst: CuDevicePtr, src: *const c_void, bytes: usize) -> Result<(), String> {
        match self {
            Self::Cuda(api) => {
                let rc = unsafe { (api.cu_memcpy_htod)(dst, src, bytes) };
                if rc != 0 {
                    Err(format!("cuMemcpyHtoD failed rc={rc}"))
                } else {
                    Ok(())
                }
            }
            Self::Hip(api) => {
                let rc = unsafe {
                    (api.hip_memcpy)(
                        dst as usize as *mut c_void,
                        src,
                        bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                };
                if rc != 0 {
                    Err(format!("hipMemcpyHtoD failed {}", api.fmt_rc(rc)))
                } else {
                    Ok(())
                }
            }
        }
    }

    #[inline]
    unsafe fn memcpy_dtoh(&self, dst: *mut c_void, src: CuDevicePtr, bytes: usize) -> Result<(), String> {
        match self {
            Self::Cuda(api) => {
                let rc = unsafe { (api.cu_memcpy_dtoh)(dst, src, bytes) };
                if rc != 0 {
                    Err(format!("cuMemcpyDtoH failed rc={rc}"))
                } else {
                    Ok(())
                }
            }
            Self::Hip(api) => {
                let rc = unsafe {
                    (api.hip_memcpy)(
                        dst,
                        src as usize as *const c_void,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                };
                if rc != 0 {
                    Err(format!("hipMemcpyDtoH failed {}", api.fmt_rc(rc)))
                } else {
                    Ok(())
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_kernel(
        &self,
        func: CuFunction,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared_mem_bytes: c_uint,
        stream: *mut c_void,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> c_int {
        match self {
            Self::Cuda(api) => unsafe {
                (api.cu_launch_kernel)(
                    func, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                    shared_mem_bytes, stream, kernel_params, extra,
                )
            },
            Self::Hip(api) => unsafe {
                (api.hip_module_launch_kernel)(
                    func, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                    shared_mem_bytes, stream, kernel_params, extra,
                )
            },
        }
    }

    #[inline]
    unsafe fn synchronize(&self) -> Result<(), String> {
        match self {
            Self::Cuda(api) => {
                let rc = unsafe { (api.cu_ctx_synchronize)() };
                if rc != 0 {
                    Err(format!("cuCtxSynchronize failed rc={rc}"))
                } else {
                    Ok(())
                }
            }
            Self::Hip(api) => {
                let rc = unsafe { (api.hip_device_synchronize)() };
                if rc != 0 {
                    Err(format!("hipDeviceSynchronize failed {}", api.fmt_rc(rc)))
                } else {
                    Ok(())
                }
            }
        }
    }

    #[inline]
    unsafe fn unload_and_destroy(&self, ctx: CuContext, module: CuModule, device_index: i32) {
        match self {
            Self::Cuda(api) => unsafe {
                let _ = (api.cu_ctx_set_current)(ctx);
                let _ = (api.cu_module_unload)(module);
                let _ = (api.cu_ctx_destroy)(ctx);
            },
            Self::Hip(api) => unsafe {
                let _ = (api.hip_set_device)(device_index);
                let _ = (api.hip_module_unload)(module);
            },
        }
    }
}

#[cfg(windows)]
unsafe fn load_cuda_api() -> Result<CudaApi, String> {
    let lib_name = CString::new("nvcuda.dll").unwrap();
    let h = unsafe { LoadLibraryA(lib_name.as_ptr()) };
    if h.is_null() {
        return Err("nvcuda.dll not found".into());
    }
    macro_rules! sym {
        ($name:literal) => {{
            let cname = CString::new($name).unwrap();
            let p = unsafe { GetProcAddress(h, cname.as_ptr()) };
            if p.is_null() {
                return Err(format!("missing CUDA symbol {}", $name));
            }
            unsafe { core::mem::transmute(p) }
        }};
    }
    macro_rules! sym_opt {
        ($name:literal) => {{
            let cname = CString::new($name).unwrap();
            let p = unsafe { GetProcAddress(h, cname.as_ptr()) };
            if p.is_null() {
                None
            } else {
                Some(unsafe { core::mem::transmute(p) })
            }
        }};
    }
    Ok(CudaApi {
        cu_init: sym!("cuInit"),
        cu_device_get_count: sym!("cuDeviceGetCount"),
        cu_device_get: sym!("cuDeviceGet"),
        cu_device_get_name: sym!("cuDeviceGetName"),
        cu_ctx_create: sym!("cuCtxCreate_v2"),
        cu_ctx_destroy: sym!("cuCtxDestroy_v2"),
        cu_ctx_set_current: sym!("cuCtxSetCurrent"),
        cu_module_load_data: sym!("cuModuleLoadData"),
        cu_module_unload: sym!("cuModuleUnload"),
        cu_module_get_function: sym!("cuModuleGetFunction"),
        cu_mem_alloc: sym!("cuMemAlloc_v2"),
        cu_mem_free: sym!("cuMemFree_v2"),
        cu_mem_get_info: sym_opt!("cuMemGetInfo_v2").or_else(|| sym_opt!("cuMemGetInfo")),
        cu_mem_host_alloc: sym_opt!("cuMemHostAlloc"),
        cu_mem_free_host: sym_opt!("cuMemFreeHost"),
        cu_mem_host_register: sym_opt!("cuMemHostRegister_v2").or_else(|| sym_opt!("cuMemHostRegister")),
        cu_mem_host_unregister: sym_opt!("cuMemHostUnregister"),
        cu_memcpy_htod: sym!("cuMemcpyHtoD_v2"),
        cu_memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
        cu_memcpy_htod_async: sym_opt!("cuMemcpyHtoDAsync_v2"),
        cu_memcpy_dtoh_async: sym_opt!("cuMemcpyDtoHAsync_v2"),
        cu_memset_d8_async: sym_opt!("cuMemsetD8Async"),
        cu_stream_create: sym_opt!("cuStreamCreate"),
        cu_stream_destroy: sym_opt!("cuStreamDestroy_v2"),
        cu_stream_synchronize: sym_opt!("cuStreamSynchronize"),
        cu_launch_kernel: sym!("cuLaunchKernel"),
        cu_ctx_synchronize: sym!("cuCtxSynchronize"),
    })
}

#[cfg(unix)]
unsafe fn load_cuda_api() -> Result<CudaApi, String> {
    let lib = unix_loader::DynLib::open_cuda()?;
    macro_rules! sym {
        ($name:literal) => {{
            let p = unsafe { lib.symbol(concat!($name, "\0").as_bytes())? };
            unsafe { core::mem::transmute(p) }
        }};
    }
    macro_rules! sym_opt {
        ($name:literal) => {{
            match unsafe { lib.symbol(concat!($name, "\0").as_bytes()) } {
                Ok(p) => Some(unsafe { core::mem::transmute(p) }),
                Err(_) => None,
            }
        }};
    }
    Ok(CudaApi {
        cu_init: sym!("cuInit"),
        cu_device_get_count: sym!("cuDeviceGetCount"),
        cu_device_get: sym!("cuDeviceGet"),
        cu_device_get_name: sym!("cuDeviceGetName"),
        cu_ctx_create: sym!("cuCtxCreate_v2"),
        cu_ctx_destroy: sym!("cuCtxDestroy_v2"),
        cu_ctx_set_current: sym!("cuCtxSetCurrent"),
        cu_module_load_data: sym!("cuModuleLoadData"),
        cu_module_unload: sym!("cuModuleUnload"),
        cu_module_get_function: sym!("cuModuleGetFunction"),
        cu_mem_alloc: sym!("cuMemAlloc_v2"),
        cu_mem_free: sym!("cuMemFree_v2"),
        cu_mem_get_info: sym_opt!("cuMemGetInfo_v2").or_else(|| sym_opt!("cuMemGetInfo")),
        cu_mem_host_alloc: sym_opt!("cuMemHostAlloc"),
        cu_mem_free_host: sym_opt!("cuMemFreeHost"),
        cu_mem_host_register: sym_opt!("cuMemHostRegister_v2").or_else(|| sym_opt!("cuMemHostRegister")),
        cu_mem_host_unregister: sym_opt!("cuMemHostUnregister"),
        cu_memcpy_htod: sym!("cuMemcpyHtoD_v2"),
        cu_memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
        cu_memcpy_htod_async: sym_opt!("cuMemcpyHtoDAsync_v2"),
        cu_memcpy_dtoh_async: sym_opt!("cuMemcpyDtoHAsync_v2"),
        cu_memset_d8_async: sym_opt!("cuMemsetD8Async"),
        cu_stream_create: sym_opt!("cuStreamCreate"),
        cu_stream_destroy: sym_opt!("cuStreamDestroy_v2"),
        cu_stream_synchronize: sym_opt!("cuStreamSynchronize"),
        cu_launch_kernel: sym!("cuLaunchKernel"),
        cu_ctx_synchronize: sym!("cuCtxSynchronize"),
        _lib: lib,
    })
}

#[cfg(not(any(windows, unix)))]
unsafe fn load_cuda_api() -> Result<CudaApi, String> {
    Err("CUDA Driver API dynamic loading is supported on Windows and Unix".into())
}

#[cfg(windows)]
unsafe fn load_hip_api() -> Result<HipApi, String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(hip_path) = std::env::var("HIP_PATH") {
        let base = hip_path.trim_end_matches(['\\', '/']);
        if !base.is_empty() {
            candidates.push(format!("{base}\\bin\\amdhip64_6.dll"));
            candidates.push(format!("{base}\\bin\\amdhip64.dll"));
        }
    }
    candidates.push("amdhip64_6.dll".into());
    candidates.push("amdhip64.dll".into());

    let mut handle: *mut c_void = core::ptr::null_mut();
    for cand in &candidates {
        if let Ok(cname) = CString::new(cand.as_str()) {
            let h = unsafe { LoadLibraryA(cname.as_ptr()) };
            if !h.is_null() {
                handle = h;
                break;
            }
        }
    }
    if handle.is_null() {
        return Err(format!(
            "AMD HIP runtime not found (tried {})",
            candidates.join(", ")
        ));
    }

    macro_rules! sym {
        ($name:literal) => {{
            let cname = CString::new($name).unwrap();
            let p = unsafe { GetProcAddress(handle, cname.as_ptr()) };
            if p.is_null() {
                return Err(format!("missing AMD HIP symbol {}", $name));
            }
            unsafe { core::mem::transmute(p) }
        }};
    }
    macro_rules! sym_opt {
        ($name:literal) => {{
            let cname = CString::new($name).unwrap();
            let p = unsafe { GetProcAddress(handle, cname.as_ptr()) };
            if p.is_null() {
                None
            } else {
                Some(unsafe { core::mem::transmute(p) })
            }
        }};
    }

    Ok(HipApi {
        hip_init: sym!("hipInit"),
        hip_get_device_count: sym!("hipGetDeviceCount"),
        hip_device_get: sym!("hipDeviceGet"),
        hip_device_get_name: sym!("hipDeviceGetName"),
        hip_set_device: sym!("hipSetDevice"),
        hip_module_load_data: sym!("hipModuleLoadData"),
        hip_module_unload: sym!("hipModuleUnload"),
        hip_module_get_function: sym!("hipModuleGetFunction"),
        hip_malloc: sym!("hipMalloc"),
        hip_free: sym!("hipFree"),
        hip_mem_get_info: sym_opt!("hipMemGetInfo"),
        hip_host_malloc: sym_opt!("hipHostMalloc"),
        hip_host_free: sym_opt!("hipHostFree"),
        hip_host_register: sym_opt!("hipHostRegister"),
        hip_host_unregister: sym_opt!("hipHostUnregister"),
        hip_memcpy: sym!("hipMemcpy"),
        hip_memcpy_async: sym_opt!("hipMemcpyAsync"),
        hip_memset_async: sym_opt!("hipMemsetAsync"),
        hip_stream_create: sym_opt!("hipStreamCreate"),
        hip_stream_destroy: sym_opt!("hipStreamDestroy"),
        hip_stream_synchronize: sym_opt!("hipStreamSynchronize"),
        hip_module_launch_kernel: sym!("hipModuleLaunchKernel"),
        hip_device_synchronize: sym!("hipDeviceSynchronize"),
        hip_get_error_string: sym_opt!("hipGetErrorString"),
    })
}

#[cfg(unix)]
unsafe fn load_hip_api() -> Result<HipApi, String> {
    let lib = unix_loader::DynLib::open_hip()?;
    macro_rules! sym {
        ($name:literal) => {{
            let p = unsafe { lib.symbol(concat!($name, "\0").as_bytes())? };
            unsafe { core::mem::transmute(p) }
        }};
    }
    macro_rules! sym_opt {
        ($name:literal) => {{
            match unsafe { lib.symbol(concat!($name, "\0").as_bytes()) } {
                Ok(p) => Some(unsafe { core::mem::transmute(p) }),
                Err(_) => None,
            }
        }};
    }
    Ok(HipApi {
        hip_init: sym!("hipInit"),
        hip_get_device_count: sym!("hipGetDeviceCount"),
        hip_device_get: sym!("hipDeviceGet"),
        hip_device_get_name: sym!("hipDeviceGetName"),
        hip_set_device: sym!("hipSetDevice"),
        hip_module_load_data: sym!("hipModuleLoadData"),
        hip_module_unload: sym!("hipModuleUnload"),
        hip_module_get_function: sym!("hipModuleGetFunction"),
        hip_malloc: sym!("hipMalloc"),
        hip_free: sym!("hipFree"),
        hip_mem_get_info: sym_opt!("hipMemGetInfo"),
        hip_host_malloc: sym_opt!("hipHostMalloc"),
        hip_host_free: sym_opt!("hipHostFree"),
        hip_host_register: sym_opt!("hipHostRegister"),
        hip_host_unregister: sym_opt!("hipHostUnregister"),
        hip_memcpy: sym!("hipMemcpy"),
        hip_memcpy_async: sym_opt!("hipMemcpyAsync"),
        hip_memset_async: sym_opt!("hipMemsetAsync"),
        hip_stream_create: sym_opt!("hipStreamCreate"),
        hip_stream_destroy: sym_opt!("hipStreamDestroy"),
        hip_stream_synchronize: sym_opt!("hipStreamSynchronize"),
        hip_module_launch_kernel: sym!("hipModuleLaunchKernel"),
        hip_device_synchronize: sym!("hipDeviceSynchronize"),
        hip_get_error_string: sym_opt!("hipGetErrorString"),
        _lib: lib,
    })
}

#[cfg(not(any(windows, unix)))]
unsafe fn load_hip_api() -> Result<HipApi, String> {
    Err("AMD HIP dynamic loading is supported on Windows and Unix".into())
}

struct PipelineSlot {
    stream: *mut c_void,
    lex_ptr: CuDevicePtr,
    lex_cap: usize,
    cg_ptr: CuDevicePtr,
    cg_cap: usize,
    host_ptr: usize,
    host_cap: usize,
    host_code_ptr: usize,
    host_code_cap: usize,
}

impl Default for PipelineSlot {
    fn default() -> Self {
        Self {
            stream: core::ptr::null_mut(),
            lex_ptr: 0,
            lex_cap: 0,
            cg_ptr: 0,
            cg_cap: 0,
            host_ptr: 0,
            host_cap: 0,
            host_code_ptr: 0,
            host_code_cap: 0,
        }
    }
}

struct PipelineState {
    slots: [PipelineSlot; 2],
}

impl Default for PipelineState {
    fn default() -> Self {
        Self {
            slots: [PipelineSlot::default(), PipelineSlot::default()],
        }
    }
}

// SAFETY: `stream` inside `PipelineSlot` is only touched while holding
// `GpuCompilerContext::scratch` Mutex (and `GpuCompilerContext` is `!Sync`).
unsafe impl Send for PipelineSlot {}
unsafe impl Send for PipelineState {}

/// RAII guard for page-locked host memory registered via `cuMemHostRegister_v2` /
/// `hipHostRegister`. Always synchronizes the associated stream before unregistering
/// if dropped early, preventing DMA-after-unregister UB.
struct PinnedHostRegGuard<'a> {
    api: &'a GpuApi,
    stream: *mut c_void,
    ptr: *mut c_void,
    synced: bool,
}

impl<'a> PinnedHostRegGuard<'a> {
    unsafe fn try_register(
        api: &'a GpuApi,
        stream: *mut c_void,
        ptr: *mut c_void,
        bytes: usize,
        enabled: bool,
        budget_bytes: usize,
    ) -> Option<Self> {
        if !enabled || bytes < 262_144 || bytes > budget_bytes || ptr.is_null() {
            return None;
        }
        if unsafe { api.host_register(ptr, bytes) } {
            Some(Self {
                api,
                stream,
                ptr,
                synced: false,
            })
        } else {
            None
        }
    }

    #[inline]
    fn mark_synced(&mut self) {
        self.synced = true;
    }
}

impl Drop for PinnedHostRegGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            if !self.synced {
                let _ = self.api.stream_synchronize(self.stream);
            }
            self.api.host_unregister(self.ptr);
        }
    }
}

#[inline]
fn resolve_pinned_host_enabled(backend: ActiveGpuBackend, env_override: Option<&str>) -> bool {
    if let Some(raw) = env_override {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => return false,
            "1" | "true" | "yes" | "on" => return true,
            _ => {}
        }
    }
    matches!(backend, ActiveGpuBackend::Hip)
}

#[inline]
fn resolve_host_register_enabled(_backend: ActiveGpuBackend, env_override: Option<&str>) -> bool {
    if let Some(raw) = env_override {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => return false,
            "1" | "true" | "yes" | "on" => return true,
            _ => {}
        }
    }
    false
}

#[inline]
fn resolve_pipeline_enabled(_backend: ActiveGpuBackend, env_override: Option<&str>) -> bool {
    if let Some(raw) = env_override {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => return false,
            "1" | "true" | "yes" | "on" => return true,
            _ => {}
        }
    }
    // Single-stream sequential VRAM reuse beat 2-stream overlap by 16–19 ms on CUDA
    // due to L2/TLB cache residency and avoiding WDDM queue contention; keep opt-in.
    false
}

#[inline]
fn profile_enabled() -> bool {
    std::env::var("GPURUSTC_PROFILE")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

#[inline]
fn resolve_e2e_chunk_bytes(
    backend: ActiveGpuBackend,
    src_len: usize,
    env_override: Option<&str>,
) -> usize {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Ok(mb) = trimmed.parse::<usize>() {
                return mb.saturating_mul(1024 * 1024);
            }
        }
    }
    match backend {
        ActiveGpuBackend::Hip => 24 * 1024 * 1024, // 24 MiB: 100K in 1 shot, 500K in 4 chunks, fits RDNA3/4 Infinity Cache
        ActiveGpuBackend::Cuda => {
            if src_len > 24 * 1024 * 1024 {
                12 * 1024 * 1024 // 12 MiB: keeps L2/TLB + driver DMA ring hot (500K 2G 44.26 ms / 101.7M LOC/s)
            } else {
                0 // Keep 20K / 100K / small crates single-shot
            }
        }
    }
}

pub struct GpuCompilerContext {
    api: GpuApi,
    ctx: CuContext,
    module: CuModule,
    scratch: std::sync::Mutex<PipelineState>,
    ram_budget: ram_budget::RamBudget,
    k_dfa_block_scan: CuFunction,
    k_dfa_scan_blocks: CuFunction,
    k_dfa_apply_prefix: CuFunction,
    k_dfa_apply_and_brace_scan: Option<CuFunction>,
    k_dfa_apply_and_token_stats: Option<CuFunction>,
    k_token_stats: CuFunction,
    k_brace_block_scan: Option<CuFunction>,
    k_brace_scan_blocks: Option<CuFunction>,
    k_fn_span_count_blocks: Option<CuFunction>,
    k_u32_scan_blocks: Option<CuFunction>,
    k_find_fn_spans_ordered: Option<CuFunction>,
    k_find_fn_spans: Option<CuFunction>,
    k_parse_fns_gpu: Option<CuFunction>,
    k_optimize_mir_gpu: Option<CuFunction>,
    k_compact_code_block_sums: Option<CuFunction>,
    k_compact_code_scan_blocks: Option<CuFunction>,
    k_compact_code_copy: Option<CuFunction>,
    k_mir_x86: CuFunction,
    k_mir_x86_small: CuFunction,
    k_mir_riscv32: Option<CuFunction>,
    k_mir_thumbv7m: Option<CuFunction>,
    k_mir_xtensa: Option<CuFunction>,
    k_mir_aarch64: Option<CuFunction>,
    pub backend: ActiveGpuBackend,
    pub device_index: i32,
    pub device_name: String,
}

// SAFETY: Moving `GpuCompilerContext` across threads is safe because every GPU method
// and `Drop` explicitly calls `bind_current()` (`cuCtxSetCurrent(self.ctx)` on CUDA,
// `hipSetDevice(self.device_index)` on AMD HIP).
// `GpuCompilerContext` intentionally remains `!Sync`: never share a single
// `&GpuCompilerContext` concurrently across multiple threads.
unsafe impl Send for GpuCompilerContext {}

impl GpuCompilerContext {
    /// Query the number of visible CUDA devices via `cuInit(0)` and `cuDeviceGetCount`.
    pub fn device_count() -> Result<i32, String> {
        Self::device_count_cuda()
    }

    fn device_count_cuda() -> Result<i32, String> {
        unsafe {
            let api = load_cuda_api()?;
            let rc = (api.cu_init)(0);
            if rc != 0 {
                return Err(format!("cuInit failed (rc={rc})"));
            }
            let mut count = 0;
            let rc = (api.cu_device_get_count)(&mut count);
            if rc != 0 {
                return Err(format!("cuDeviceGetCount failed (rc={rc})"));
            }
            Ok(count)
        }
    }

    fn device_count_hip() -> Result<i32, String> {
        unsafe {
            let api = load_hip_api()?;
            let rc = (api.hip_init)(0);
            if rc != 0 {
                return Err(format!("hipInit failed ({})", api.fmt_rc(rc)));
            }
            let mut count = 0;
            let rc = (api.hip_get_device_count)(&mut count);
            if rc != 0 {
                return Err(format!("hipGetDeviceCount failed ({})", api.fmt_rc(rc)));
            }
            Ok(count)
        }
    }

    /// Query the active GPU backend and visible device count for `backend`
    /// (`Auto` checks CUDA first, then AMD HIP).
    pub fn device_count_for(backend: GpuBackend) -> Result<(ActiveGpuBackend, i32), String> {
        match backend {
            GpuBackend::Cuda => Ok((ActiveGpuBackend::Cuda, Self::device_count_cuda()?)),
            GpuBackend::Hip => Ok((ActiveGpuBackend::Hip, Self::device_count_hip()?)),
            GpuBackend::Auto => match Self::device_count_cuda() {
                Ok(n) if n > 0 => Ok((ActiveGpuBackend::Cuda, n)),
                cuda_res => match Self::device_count_hip() {
                    Ok(n) if n > 0 => Ok((ActiveGpuBackend::Hip, n)),
                    hip_res => Err(format!(
                        "no CUDA or AMD HIP GPU available (cuda: {}; hip: {})",
                        match cuda_res {
                            Ok(n) => format!("{n} devices"),
                            Err(e) => e,
                        },
                        match hip_res {
                            Ok(n) => format!("{n} devices"),
                            Err(e) => e,
                        }
                    )),
                },
            },
        }
    }

    /// Initialize CUDA device 0 and load a `.fatbin` (precompiled SASS + PTX fallback)
    /// or `.ptx` kernel module.
    pub fn try_new(kernel_path: &Path) -> Result<Self, String> {
        Self::try_new_on_device(kernel_path, 0)
    }

    /// Initialize a specific CUDA device index and load a `.fatbin` (precompiled SASS +
    /// PTX fallback) or `.ptx` kernel module.
    pub fn try_new_on_device(kernel_path: &Path, device_index: i32) -> Result<Self, String> {
        Self::try_new_on_device_with_backend(kernel_path, device_index, GpuBackend::Cuda)
    }

    /// Initialize a specific device index using either NVIDIA CUDA, AMD HIP, or `Auto`.
    pub fn try_new_on_device_with_backend(
        kernel_path: &Path,
        device_index: i32,
        backend: GpuBackend,
    ) -> Result<Self, String> {
        let mut kernel_bytes = std::fs::read(kernel_path)
            .map_err(|e| format!("failed to read kernel module {}: {e}", kernel_path.display()))?;
        if !is_binary_kernel_module(kernel_path, &kernel_bytes) {
            // Text PTX must be NUL-terminated for cuModuleLoadData.
            kernel_bytes.push(0);
        }

        let target = match backend {
            GpuBackend::Cuda => ActiveGpuBackend::Cuda,
            GpuBackend::Hip => ActiveGpuBackend::Hip,
            GpuBackend::Auto => match Self::device_count_cuda() {
                Ok(n) if n > 0 => ActiveGpuBackend::Cuda,
                _ => ActiveGpuBackend::Hip,
            },
        };

        unsafe {
            match target {
                ActiveGpuBackend::Cuda => Self::init_cuda_context(&kernel_bytes, device_index),
                ActiveGpuBackend::Hip => Self::init_hip_context(&kernel_bytes, device_index),
            }
        }
    }

    unsafe fn init_cuda_context(kernel_bytes: &[u8], device_index: i32) -> Result<Self, String> {
        unsafe {
            let api = load_cuda_api()?;
            let rc = (api.cu_init)(0);
            if rc != 0 { return Err(format!("cuInit failed (rc={rc})")); }
            let mut count = 0;
            let rc = (api.cu_device_get_count)(&mut count);
            if rc != 0 || count <= 0 { return Err(format!("no CUDA GPU available (rc={rc}, count={count})")); }
            if device_index < 0 || device_index >= count {
                return Err(format!(
                    "CUDA device index {device_index} out of range (available: 0..{count})"
                ));
            }
            let mut dev = 0;
            let rc = (api.cu_device_get)(&mut dev, device_index);
            if rc != 0 { return Err(format!("cuDeviceGet({device_index}) failed (rc={rc})")); }
            let mut name_buf = [0u8; 128];
            let _ = (api.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 128, dev);
            let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
            let device_name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();

            let mut ctx = core::ptr::null_mut();
            let rc = (api.cu_ctx_create)(&mut ctx, 0, dev);
            if rc != 0 { return Err(format!("cuCtxCreate_v2 failed (rc={rc})")); }

            let mut module = core::ptr::null_mut();
            let rc = (api.cu_module_load_data)(&mut module, kernel_bytes.as_ptr() as *const c_void);
            if rc != 0 {
                let _ = (api.cu_ctx_destroy)(ctx);
                return Err(format!("cuModuleLoadData failed (rc={rc})"));
            }

            Self::finish_init(GpuApi::Cuda(api), ctx, module, device_index, device_name)
        }
    }

    unsafe fn init_hip_context(kernel_bytes: &[u8], device_index: i32) -> Result<Self, String> {
        unsafe {
            let api = load_hip_api()?;
            let rc = (api.hip_init)(0);
            if rc != 0 {
                return Err(format!("hipInit failed ({})", api.fmt_rc(rc)));
            }
            let mut count = 0;
            let rc = (api.hip_get_device_count)(&mut count);
            if rc != 0 || count <= 0 {
                return Err(format!(
                    "no AMD HIP GPU available ({}, count={count})",
                    api.fmt_rc(rc)
                ));
            }
            if device_index < 0 || device_index >= count {
                return Err(format!(
                    "AMD HIP device index {device_index} out of range (available: 0..{count})"
                ));
            }
            let mut dev = 0;
            let rc = (api.hip_device_get)(&mut dev, device_index);
            if rc != 0 {
                return Err(format!(
                    "hipDeviceGet({device_index}) failed ({})",
                    api.fmt_rc(rc)
                ));
            }
            let mut name_buf = [0u8; 128];
            let _ = (api.hip_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 128, dev);
            let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
            let raw_name = String::from_utf8_lossy(&name_buf[..nul]).trim().to_string();
            let device_name = if raw_name.is_empty() {
                format!("AMD HIP GPU {device_index}")
            } else {
                raw_name
            };

            let rc = (api.hip_set_device)(device_index);
            if rc != 0 {
                return Err(format!(
                    "hipSetDevice({device_index}) failed ({})",
                    api.fmt_rc(rc)
                ));
            }

            let mut module = core::ptr::null_mut();
            let rc = (api.hip_module_load_data)(&mut module, kernel_bytes.as_ptr() as *const c_void);
            if rc != 0 {
                return Err(format!(
                    "hipModuleLoadData failed ({})",
                    api.fmt_rc(rc)
                ));
            }

            Self::finish_init(
                GpuApi::Hip(api),
                core::ptr::null_mut(),
                module,
                device_index,
                device_name,
            )
        }
    }

    fn module_get_function(api: &GpuApi, module: CuModule, name: &str) -> Result<CuFunction, String> {
        let c = CString::new(name).unwrap();
        let mut f = core::ptr::null_mut();
        match api {
            GpuApi::Cuda(capi) => {
                let r = unsafe { (capi.cu_module_get_function)(&mut f, module, c.as_ptr()) };
                if r != 0 {
                    Err(format!("cuModuleGetFunction({name}) failed (rc={r})"))
                } else {
                    Ok(f)
                }
            }
            GpuApi::Hip(hapi) => {
                let r = unsafe { (hapi.hip_module_get_function)(&mut f, module, c.as_ptr()) };
                if r != 0 {
                    Err(format!("hipModuleGetFunction({name}) failed ({})", hapi.fmt_rc(r)))
                } else {
                    Ok(f)
                }
            }
        }
    }

    fn finish_init(
        api: GpuApi,
        ctx: CuContext,
        module: CuModule,
        device_index: i32,
        device_name: String,
    ) -> Result<Self, String> {
        let get_fn = |name: &str| Self::module_get_function(&api, module, name);
        let loaded = (|| -> Result<_, String> {
            let k_mir_x86 = get_fn("k_mir_to_x86_64")?;
            let k_mir_x86_small = get_fn("k_mir_to_x86_64_small").unwrap_or(k_mir_x86);
            Ok((
                get_fn("k_dfa_block_scan")?,
                get_fn("k_dfa_scan_blocks")?,
                get_fn("k_dfa_apply_prefix")?,
                get_fn("k_dfa_apply_and_brace_scan").ok(),
                get_fn("k_dfa_apply_and_token_stats").ok(),
                get_fn("k_token_stats_gpu")?,
                get_fn("k_brace_block_scan").ok(),
                get_fn("k_brace_scan_blocks").ok(),
                get_fn("k_fn_span_count_blocks").ok(),
                get_fn("k_u32_scan_blocks").ok(),
                get_fn("k_find_fn_spans_ordered").ok(),
                get_fn("k_find_fn_spans").ok(),
                get_fn("k_parse_fns_gpu").ok(),
                get_fn("k_optimize_mir_gpu").ok(),
                get_fn("k_compact_code_block_sums").ok(),
                get_fn("k_compact_code_scan_blocks").ok(),
                get_fn("k_compact_code_copy").ok(),
                k_mir_x86,
                k_mir_x86_small,
                get_fn("k_mir_to_riscv32").ok(),
                get_fn("k_mir_to_thumbv7m").ok(),
                get_fn("k_mir_to_xtensa").ok(),
                get_fn("k_mir_to_aarch64").ok(),
            ))
        })();

        match loaded {
            Ok((
                k_dfa_block_scan,
                k_dfa_scan_blocks,
                k_dfa_apply_prefix,
                k_dfa_apply_and_brace_scan,
                k_dfa_apply_and_token_stats,
                k_token_stats,
                k_brace_block_scan,
                k_brace_scan_blocks,
                k_fn_span_count_blocks,
                k_u32_scan_blocks,
                k_find_fn_spans_ordered,
                k_find_fn_spans,
                k_parse_fns_gpu,
                k_optimize_mir_gpu,
                k_compact_code_block_sums,
                k_compact_code_scan_blocks,
                k_compact_code_copy,
                k_mir_x86,
                k_mir_x86_small,
                k_mir_riscv32,
                k_mir_thumbv7m,
                k_mir_xtensa,
                k_mir_aarch64,
            )) => {
                let backend = api.active_backend();
                let stream0 = unsafe { api.stream_create() };
                let mut state = PipelineState::default();
                state.slots[0].stream = stream0;
                let ram_budget = ram_budget::current_ram_budget(1);
                Ok(Self {
                    k_dfa_block_scan,
                    k_dfa_scan_blocks,
                    k_dfa_apply_prefix,
                    k_dfa_apply_and_brace_scan,
                    k_dfa_apply_and_token_stats,
                    k_token_stats,
                    k_brace_block_scan,
                    k_brace_scan_blocks,
                    k_fn_span_count_blocks,
                    k_u32_scan_blocks,
                    k_find_fn_spans_ordered,
                    k_find_fn_spans,
                    k_parse_fns_gpu,
                    k_optimize_mir_gpu,
                    k_compact_code_block_sums,
                    k_compact_code_scan_blocks,
                    k_compact_code_copy,
                    k_mir_x86,
                    k_mir_x86_small,
                    k_mir_riscv32,
                    k_mir_thumbv7m,
                    k_mir_xtensa,
                k_mir_aarch64,
                    backend,
                    api,
                    ctx,
                    module,
                    scratch: std::sync::Mutex::new(state),
                    ram_budget,
                    device_index,
                    device_name,
                })
            }
            Err(err) => {
                unsafe {
                    api.unload_and_destroy(ctx, module, device_index);
                }
                Err(err)
            }
        }
    }

    fn bind_current(&self) -> Result<(), String> {
        self.api.bind_device(self.ctx, self.device_index)
    }

    /// Query live `(free_bytes, total_bytes)` VRAM for this GPU context.
    pub fn query_vram_info(&self) -> Option<(usize, usize)> {
        self.bind_current().ok()?;
        unsafe { self.api.mem_get_info() }
    }

    /// Return the adaptive host RAM / pinned DMA budget computed for this GPU context.
    pub fn ram_budget(&self) -> ram_budget::RamBudget {
        self.ram_budget
    }

    fn set_ram_budget_for_pool(&mut self, gpu_count: usize) {
        self.ram_budget = ram_budget::current_ram_budget(gpu_count);
    }

    fn e2e_chunk_bytes(&self, src_len: usize) -> usize {
        let raw = std::env::var("GPURUSTC_CHUNK_MB").ok();
        resolve_e2e_chunk_bytes(self.backend, src_len, raw.as_deref())
    }

    fn pinned_host_enabled(&self) -> bool {
        if self.ram_budget.pinned_budget_bytes < 262_144 {
            return false;
        }
        let raw = std::env::var("GPURUSTC_PINNED_HOST").ok();
        resolve_pinned_host_enabled(self.backend, raw.as_deref())
    }

    fn host_register_enabled(&self) -> bool {
        if self.ram_budget.pinned_budget_bytes < 262_144 {
            return false;
        }
        let raw = std::env::var("GPURUSTC_HOST_REGISTER").ok();
        resolve_host_register_enabled(self.backend, raw.as_deref())
    }

    fn pipeline_enabled(&self) -> bool {
        if self.ram_budget.max_pipeline_slots < 2 {
            return false;
        }
        let raw = std::env::var("GPURUSTC_PIPELINE").ok();
        resolve_pipeline_enabled(self.backend, raw.as_deref())
    }

    #[inline]
    unsafe fn ensure_slot_stream(&self, slot: &mut PipelineSlot) -> *mut c_void {
        if slot.stream.is_null() {
            slot.stream = unsafe { self.api.stream_create() };
        }
        slot.stream
    }

    unsafe fn ensure_pinned_host(
        &self,
        cur_ptr: &mut usize,
        cur_cap: &mut usize,
        needed: usize,
        min_bytes: usize,
        max_total_bytes: usize,
        other_cap: usize,
    ) -> Option<*mut u8> {
        if needed < min_bytes || !self.pinned_host_enabled() {
            return None;
        }
        if *cur_ptr != 0 && *cur_cap >= needed {
            return Some(*cur_ptr as *mut u8);
        }
        let avail_for_slot = max_total_bytes.saturating_sub(other_cap);
        let alloc_sz = needed
            .saturating_add(needed / 8)
            .min(avail_for_slot)
            .max(needed)
            .max(4096)
            .next_multiple_of(4096);
        if other_cap.saturating_add(alloc_sz) > max_total_bytes {
            return None;
        }
        let new_ptr = unsafe { self.api.host_alloc_pinned(alloc_sz)? };
        if *cur_ptr != 0 {
            unsafe { self.api.host_free_pinned(*cur_ptr) };
        }
        *cur_ptr = new_ptr;
        *cur_cap = alloc_sz;
        Some(new_ptr as *mut u8)
    }

    unsafe fn ensure_scratch_buf(
        &self,
        cur_ptr: &mut CuDevicePtr,
        cur_cap: &mut usize,
        needed: usize,
        add_headroom: bool,
    ) -> Result<CuDevicePtr, String> {
        if *cur_ptr != 0 && *cur_cap >= needed {
            return Ok(*cur_ptr);
        }
        if *cur_ptr != 0 {
            unsafe { self.api.mem_free(*cur_ptr) };
            *cur_ptr = 0;
            *cur_cap = 0;
        }
        let with_headroom = if add_headroom {
            needed.saturating_add(needed / 8)
        } else {
            needed
        };
        let alloc_sz = with_headroom.max(4096).next_multiple_of(4096);
        let ptr = unsafe { self.api.mem_alloc(alloc_sz)? };
        *cur_ptr = ptr;
        *cur_cap = alloc_sz;
        Ok(ptr)
    }

    /// Run the 3-pass block-level shared-memory 9-state DFA monoid lexer on CUDA cores.
    pub fn dfa_lex_gpu(&self, src: &[u8]) -> Result<Vec<u8>, String> {
        self.bind_current()?;
        let n = src.len();
        if n == 0 { return Ok(Vec::new()); }
        let n_u32 = n as u32;
        let num_blocks = (n_u32 + 1023) / 1024;

        // Single contiguous device buffer: [src | states | block_totals] (16-byte aligned)
        let off_st = (n + 15) & !15;
        let off_totals = (off_st + n + 15) & !15;
        let totals_bytes = (num_blocks as usize) * 9;
        let total_bytes = off_totals + totals_bytes;

        let mut scratch_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = &mut scratch_guard.slots[0];
        unsafe {
            let d_buf: CuDevicePtr = self.ensure_scratch_buf(
                &mut scratch.lex_ptr,
                &mut scratch.lex_cap,
                total_bytes,
                false,
            )?;

            let mut d_src = d_buf;
            let mut d_st = d_buf + off_st as u64;
            let mut d_totals = d_buf + off_totals as u64;

            self.api.memcpy_htod(d_src, src.as_ptr() as *const c_void, n).map_err(|e| format!("cuMemcpyHtoD(src): {e}"))?;

            // Pass 1: Block-level shared-memory reduction (1024 bytes/block, 256 threads)
            let mut n_arg = n_u32;
            let mut p_pass1: [*mut c_void; 3] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_totals as *mut _ as *mut c_void,
                &mut n_arg as *mut _ as *mut c_void,
            ];
            let rc = self.api.launch_kernel(
                self.k_dfa_block_scan, num_blocks, 1, 1, 256, 1, 1,
                0, core::ptr::null_mut(), p_pass1.as_mut_ptr(), core::ptr::null_mut(),
            );
            if rc != 0 { return Err(format!("k_dfa_block_scan failed {}", self.api.fmt_rc(rc))); }

            // Pass 2: Single-block inclusive scan over block_totals
            if num_blocks > 1 {
                let mut nb_arg = num_blocks;
                let mut p_pass2: [*mut c_void; 2] = [
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut nb_arg as *mut _ as *mut c_void,
                ];
                let rc = self.api.launch_kernel(
                    self.k_dfa_scan_blocks, 1, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass2.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 { return Err(format!("k_dfa_scan_blocks failed {}", self.api.fmt_rc(rc))); }
            }

            // Pass 3: Apply block prefix and emit final uint8_t states
            let mut n_arg3 = n_u32;
            let mut p_pass3: [*mut c_void; 4] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_totals as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut n_arg3 as *mut _ as *mut c_void,
            ];
            let rc = self.api.launch_kernel(
                self.k_dfa_apply_prefix, num_blocks, 1, 1, 256, 1, 1,
                0, core::ptr::null_mut(), p_pass3.as_mut_ptr(), core::ptr::null_mut(),
            );
            if rc != 0 { return Err(format!("k_dfa_apply_prefix failed {}", self.api.fmt_rc(rc))); }

            self.api.synchronize().map_err(|e| format!("cuCtxSynchronize: {e}"))?;

            let mut out = vec![0u8; n];
            self.api.memcpy_dtoh(out.as_mut_ptr() as *mut c_void, d_st, n).map_err(|e| format!("cuMemcpyDtoH(states): {e}"))?;
            Ok(out)
        }
    }

    /// Internal helper: runs 3-pass DFA lexing + `k_token_stats_gpu` (or fused
    /// `k_dfa_apply_and_token_stats` with zero global `states` buffer when
    /// `!copy_states_dtoh`) in a single VRAM allocation on `self.stream`.
    fn run_dfa_and_stats_gpu(
        &self,
        src: &[u8],
        copy_states_dtoh: bool,
    ) -> Result<(Vec<u8>, [u64; 4]), String> {
        self.bind_current()?;
        let n = src.len();
        if n == 0 {
            return Ok((Vec::new(), [0u64; 4]));
        }
        let n_u32 = n as u32;
        let num_blocks = (n_u32 + 1023) / 1024;
        let fused_stats_k = if !copy_states_dtoh {
            self.k_dfa_apply_and_token_stats
        } else {
            None
        };

        // Single contiguous device buffer (16-byte aligned):
        // Fused (!copy_states_dtoh): [src | block_totals | stats_out] (50% less VRAM, zero states writes/reads!)
        // Standard:                  [src | states | block_totals | stats_out]
        let off_st = (n + 15) & !15;
        let off_totals = if fused_stats_k.is_some() {
            off_st
        } else {
            (off_st + n + 15) & !15
        };
        let totals_bytes = (num_blocks as usize) * 9;
        let off_stats = (off_totals + totals_bytes + 15) & !15;
        let stats_bytes = 4 * core::mem::size_of::<u64>();
        let total_bytes = off_stats + stats_bytes;

        let prof = profile_enabled();
        let t_alloc = std::time::Instant::now();
        let mut scratch_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = &mut scratch_guard.slots[0];
        let budget_bytes = self.ram_budget.pinned_budget_bytes;
        let host_reg_on = self.host_register_enabled();
        unsafe {
            let d_buf: CuDevicePtr = self.ensure_scratch_buf(
                &mut scratch.lex_ptr,
                &mut scratch.lex_cap,
                total_bytes,
                false,
            )?;
            let alloc_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;

            let mut d_src = d_buf;
            let mut d_st = d_buf + off_st as u64;
            let mut d_totals = d_buf + off_totals as u64;
            let mut d_stats = d_buf + off_stats as u64;
            let stream = self.ensure_slot_stream(scratch);

            let t_h2d = std::time::Instant::now();
            let mut src_reg = PinnedHostRegGuard::try_register(
                &self.api,
                stream,
                src.as_ptr() as *mut c_void,
                n,
                host_reg_on,
                budget_bytes,
            );
            if src_reg.is_some() {
                self.api
                    .memcpy_htod_async(d_src, src.as_ptr() as *const c_void, n, stream)
                    .map_err(|e| format!("memcpyHtoDAsync(src_zerocopy): {e}"))?;
            } else if let Some(hbuf) = self.ensure_pinned_host(
                &mut scratch.host_ptr,
                &mut scratch.host_cap,
                n,
                65_536,
                budget_bytes,
                scratch.host_code_cap,
            ) {
                core::ptr::copy_nonoverlapping(src.as_ptr(), hbuf, n);
                self.api
                    .memcpy_htod_async(d_src, hbuf as *const c_void, n, stream)
                    .map_err(|e| format!("memcpyHtoDAsync(src_pinned): {e}"))?;
            } else {
                self.api
                    .memcpy_htod_async(d_src, src.as_ptr() as *const c_void, n, stream)
                    .map_err(|e| format!("memcpyHtoDAsync(src): {e}"))?;
            }
            self.api
                .memset_zero_async(d_stats, stats_bytes, stream)
                .map_err(|e| format!("memsetZeroAsync(stats): {e}"))?;
            let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1000.0;

            let t_k = std::time::Instant::now();
            // Pass 1: Block-level shared-memory reduction (1024 bytes/block, 256 threads)
            let mut n_arg = n_u32;
            let mut p_pass1: [*mut c_void; 3] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_totals as *mut _ as *mut c_void,
                &mut n_arg as *mut _ as *mut c_void,
            ];
            let rc = self.api.launch_kernel(
                self.k_dfa_block_scan, num_blocks, 1, 1, 256, 1, 1,
                0, stream, p_pass1.as_mut_ptr(), core::ptr::null_mut(),
            );
            if rc != 0 { return Err(format!("k_dfa_block_scan failed {}", self.api.fmt_rc(rc))); }

            // Pass 2: Single-block inclusive scan over block_totals
            if num_blocks > 1 {
                let mut nb_arg = num_blocks;
                let mut p_pass2: [*mut c_void; 2] = [
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut nb_arg as *mut _ as *mut c_void,
                ];
                let rc = self.api.launch_kernel(
                    self.k_dfa_scan_blocks, 1, 1, 1, 256, 1, 1,
                    0, stream, p_pass2.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 { return Err(format!("k_dfa_scan_blocks failed {}", self.api.fmt_rc(rc))); }
            }

            if let Some(k_fused) = fused_stats_k {
                // Fused Pass 3+4: apply DFA prefix + count tokens/keywords in LDS (zero d_st!)
                let mut n_arg34 = n_u32;
                let mut p_pass34: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut n_arg34 as *mut _ as *mut c_void,
                    &mut d_stats as *mut _ as *mut c_void,
                ];
                let rc = self.api.launch_kernel(
                    k_fused, num_blocks, 1, 1, 256, 1, 1,
                    0, stream, p_pass34.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 { return Err(format!("k_dfa_apply_and_token_stats failed {}", self.api.fmt_rc(rc))); }
            } else {
                // Pass 3: Apply block prefix and emit final uint8_t states
                let mut n_arg3 = n_u32;
                let mut p_pass3: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut n_arg3 as *mut _ as *mut c_void,
                ];
                let rc = self.api.launch_kernel(
                    self.k_dfa_apply_prefix, num_blocks, 1, 1, 256, 1, 1,
                    0, stream, p_pass3.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 { return Err(format!("k_dfa_apply_prefix failed {}", self.api.fmt_rc(rc))); }

                // Pass 4: Parallel GPU token & keyword scanner directly on (d_src, d_st) in VRAM
                let mut n_arg4 = n_u32;
                let mut p_pass4: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut n_arg4 as *mut _ as *mut c_void,
                    &mut d_stats as *mut _ as *mut c_void,
                ];
                let rc = self.api.launch_kernel(
                    self.k_token_stats, num_blocks, 1, 1, 256, 1, 1,
                    0, stream, p_pass4.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 { return Err(format!("k_token_stats_gpu failed {}", self.api.fmt_rc(rc))); }
            }

            let mut stats = [0u64; 4];
            let mut states = if copy_states_dtoh {
                let mut v = Vec::with_capacity(n);
                v.set_len(n);
                v
            } else {
                Vec::new()
            };
            let pinned_stats = self.ensure_pinned_host(
                &mut scratch.host_code_ptr,
                &mut scratch.host_code_cap,
                stats_bytes,
                0,
                budget_bytes,
                scratch.host_cap,
            );
            if let Some(hp) = pinned_stats {
                self.api
                    .memcpy_dtoh_async(hp as *mut c_void, d_stats, stats_bytes, stream)
                    .map_err(|e| format!("memcpyDtoHAsync(stats): {e}"))?;
            } else {
                self.api
                    .memcpy_dtoh_async(stats.as_mut_ptr() as *mut c_void, d_stats, stats_bytes, stream)
                    .map_err(|e| format!("memcpyDtoHAsync(stats): {e}"))?;
            }
            if copy_states_dtoh {
                self.api
                    .memcpy_dtoh_async(states.as_mut_ptr() as *mut c_void, d_st, n, stream)
                    .map_err(|e| format!("memcpyDtoHAsync(states): {e}"))?;
            }

            self.api.stream_synchronize(stream).map_err(|e| format!("streamSynchronize(corpus): {e}"))?;
            if let Some(mut g) = src_reg.take() {
                g.mark_synced();
            }
            let lex_k_ms = t_k.elapsed().as_secs_f64() * 1000.0;

            let t_d2h = std::time::Instant::now();
            if let Some(hp) = pinned_stats {
                core::ptr::copy_nonoverlapping(hp, stats.as_mut_ptr() as *mut u8, stats_bytes);
            }
            let d2h_ms = t_d2h.elapsed().as_secs_f64() * 1000.0;

            if prof {
                eprintln!(
                    "[gpurustc PROFILE] backend={} op=corpus n={n}B fused={} | alloc={alloc_ms:.2}ms h2d={h2d_ms:.2}ms lex_k={lex_k_ms:.2}ms d2h={d2h_ms:.2}ms",
                    self.backend.as_str(),
                    fused_stats_k.is_some()
                );
            }

            Ok((states, stats))
        }
    }

    /// Run 3-pass DFA lexing + GPU-side parallel token/keyword stats in one VRAM pass.
    /// Returns `(states, [total_tokens, fn_count, struct_count, impl_count])`.
    pub fn corpus_lex_and_count_gpu(&self, src: &[u8]) -> Result<(Vec<u8>, [u64; 4]), String> {
        self.run_dfa_and_stats_gpu(src, true)
    }

    /// Run 3-pass DFA lexing + GPU-side parallel token/keyword stats without copying
    /// the per-byte `states` array back to host memory.
    /// Returns `[total_tokens, fn_count, struct_count, impl_count]`.
    pub fn corpus_stats_only_gpu(&self, src: &[u8]) -> Result<[u64; 4], String> {
        let (_, stats) = self.run_dfa_and_stats_gpu(src, false)?;
        Ok(stats)
    }

    /// Run 3-pass DFA lexing + deterministic block-prefix-sum brace-depth & top-level `fn` span
    /// discovery entirely in VRAM (zero per-byte `states` D2H copy, zero `atomicAdd`, zero CPU sort).
    /// Returns sorted `(start_byte, end_byte)` pairs (inclusive of closing `}`),
    /// where `start_byte` points directly to the `fn` keyword.
    pub fn find_fn_spans_gpu(&self, src: &[u8]) -> Result<Vec<(u32, u32)>, String> {
        self.bind_current()?;
        let n = src.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let k_brace_block_scan = self
            .k_brace_block_scan
            .ok_or_else(|| "kernel k_brace_block_scan not found in loaded module".to_string())?;
        let k_brace_scan_blocks = self
            .k_brace_scan_blocks
            .ok_or_else(|| "kernel k_brace_scan_blocks not found in loaded module".to_string())?;

        let ordered_kernels = match (
            self.k_fn_span_count_blocks,
            self.k_u32_scan_blocks,
            self.k_find_fn_spans_ordered,
        ) {
            (Some(c), Some(s), Some(o)) => Some((c, s, o)),
            _ => None,
        };
        let k_find_fn_spans_legacy = if ordered_kernels.is_none() {
            Some(
                self.k_find_fn_spans
                    .ok_or_else(|| "kernel k_find_fn_spans not found in loaded module".to_string())?,
            )
        } else {
            None
        };

        let n_u32 = n as u32;
        let num_blocks = (n_u32 + 1023) / 1024;
        // Strict upper bound for valid `fn a(){}` (8 bytes/fn), with headroom for small inputs.
        let max_fns = ((n / 8) + 64).min(n.max(64)) as u32;

        // Single contiguous device buffer (16-byte aligned):
        // [src | states | dfa_totals | brace_deltas | blk_starts | blk_ends | counts(2*u32) | fn_starts | fn_ends]
        let off_st = (n + 15) & !15;
        let off_totals = (off_st + n + 15) & !15;
        let totals_bytes = (num_blocks as usize) * 9;
        let off_bdeltas = (off_totals + totals_bytes + 15) & !15;
        let bdeltas_bytes = (num_blocks as usize) * core::mem::size_of::<i32>();
        let blk_cnt_bytes = if ordered_kernels.is_some() {
            (num_blocks as usize) * core::mem::size_of::<u32>()
        } else {
            0
        };
        let off_blk_starts = (off_bdeltas + bdeltas_bytes + 15) & !15;
        let off_blk_ends = (off_blk_starts + blk_cnt_bytes + 15) & !15;
        let off_counts = (off_blk_ends + blk_cnt_bytes + 15) & !15;
        let counts_bytes = 2 * core::mem::size_of::<u32>();
        let off_starts = (off_counts + counts_bytes + 15) & !15;
        let spans_bytes = (max_fns as usize) * core::mem::size_of::<u32>();
        let off_ends = (off_starts + spans_bytes + 15) & !15;
        let total_bytes = off_ends + spans_bytes;

        unsafe {
            let d_buf: CuDevicePtr = self.api.mem_alloc(total_bytes)?;

            let mut d_src = d_buf;
            let mut d_st = d_buf + off_st as u64;
            let mut d_totals = d_buf + off_totals as u64;
            let mut d_bdeltas = d_buf + off_bdeltas as u64;
            let mut d_blk_starts = d_buf + off_blk_starts as u64;
            let mut d_blk_ends = d_buf + off_blk_ends as u64;
            let mut d_counts = d_buf + off_counts as u64;
            let mut d_starts = d_buf + off_starts as u64;
            let mut d_ends = d_buf + off_ends as u64;

            let res = (|| -> Result<Vec<(u32, u32)>, String> {
                self.api.memcpy_htod(d_src, src.as_ptr() as *const c_void, n).map_err(|e| format!("cuMemcpyHtoD(src): {e}"))?;
                if ordered_kernels.is_none() {
                    let zero_counts = [0u32; 2];
                    self.api.memcpy_htod(d_counts, zero_counts.as_ptr() as *const c_void, counts_bytes).map_err(|e| format!("cuMemcpyHtoD(counts_zero): {e}"))?;
                }

                // Pass 1: DFA block scan
                let mut n_arg1 = n_u32;
                let mut p_pass1: [*mut c_void; 3] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut n_arg1 as *mut _ as *mut c_void,
                ];
                let rc = self.api.launch_kernel(
                    self.k_dfa_block_scan, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass1.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_block_scan failed {}", self.api.fmt_rc(rc)));
                }

                // Pass 2: DFA block prefix scan
                if num_blocks > 1 {
                    let mut nb_arg = num_blocks;
                    let mut p_pass2: [*mut c_void; 2] = [
                        &mut d_totals as *mut _ as *mut c_void,
                        &mut nb_arg as *mut _ as *mut c_void,
                    ];
                    let rc = self.api.launch_kernel(
                        self.k_dfa_scan_blocks, 1, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass2.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_dfa_scan_blocks failed {}", self.api.fmt_rc(rc)));
                    }
                }

                // Pass 3+4: Fused DFA apply prefix + brace block net delta scan when available
                if let Some(k_fused) = self.k_dfa_apply_and_brace_scan {
                    let mut n_arg34 = n_u32;
                    let mut p_pass34: [*mut c_void; 5] = [
                        &mut d_src as *mut _ as *mut c_void,
                        &mut d_totals as *mut _ as *mut c_void,
                        &mut d_st as *mut _ as *mut c_void,
                        &mut d_bdeltas as *mut _ as *mut c_void,
                        &mut n_arg34 as *mut _ as *mut c_void,
                    ];
                    let rc = self.api.launch_kernel(
                        k_fused, num_blocks, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass34.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_dfa_apply_and_brace_scan failed {}", self.api.fmt_rc(rc)));
                    }
                } else {
                    // Fallback for legacy precompiled fatbin without fused kernel
                    let mut n_arg3 = n_u32;
                    let mut p_pass3: [*mut c_void; 4] = [
                        &mut d_src as *mut _ as *mut c_void,
                        &mut d_totals as *mut _ as *mut c_void,
                        &mut d_st as *mut _ as *mut c_void,
                        &mut n_arg3 as *mut _ as *mut c_void,
                    ];
                    let rc = self.api.launch_kernel(
                        self.k_dfa_apply_prefix, num_blocks, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass3.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_dfa_apply_prefix failed {}", self.api.fmt_rc(rc)));
                    }

                    let mut n_arg4 = n_u32;
                    let mut p_pass4: [*mut c_void; 4] = [
                        &mut d_src as *mut _ as *mut c_void,
                        &mut d_st as *mut _ as *mut c_void,
                        &mut d_bdeltas as *mut _ as *mut c_void,
                        &mut n_arg4 as *mut _ as *mut c_void,
                    ];
                    let rc = self.api.launch_kernel(
                        k_brace_block_scan, num_blocks, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass4.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_brace_block_scan failed {}", self.api.fmt_rc(rc)));
                    }
                }

                // Pass 5: Brace block prefix sum
                if num_blocks > 1 {
                    let mut nb_arg5 = num_blocks;
                    let mut p_pass5: [*mut c_void; 2] = [
                        &mut d_bdeltas as *mut _ as *mut c_void,
                        &mut nb_arg5 as *mut _ as *mut c_void,
                    ];
                    let rc = self.api.launch_kernel(
                        k_brace_scan_blocks, 1, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass5.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_brace_scan_blocks failed {}", self.api.fmt_rc(rc)));
                    }
                }

                // Pass 6: Deterministic ordered span emission (or legacy atomic fallback)
                if let Some((k_count_blocks, k_u32_scan, k_find_ordered)) = ordered_kernels {
                    let mut n_arg6a = n_u32;
                    let mut p_pass6a: [*mut c_void; 6] = [
                        &mut d_src as *mut _ as *mut c_void,
                        &mut d_st as *mut _ as *mut c_void,
                        &mut d_bdeltas as *mut _ as *mut c_void,
                        &mut n_arg6a as *mut _ as *mut c_void,
                        &mut d_blk_starts as *mut _ as *mut c_void,
                        &mut d_blk_ends as *mut _ as *mut c_void,
                    ];
                    let rc = self.api.launch_kernel(
                        k_count_blocks, num_blocks, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass6a.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_fn_span_count_blocks failed {}", self.api.fmt_rc(rc)));
                    }

                    let mut nb_arg6b = num_blocks;
                    let mut p_pass6b: [*mut c_void; 4] = [
                        &mut d_blk_starts as *mut _ as *mut c_void,
                        &mut d_blk_ends as *mut _ as *mut c_void,
                        &mut nb_arg6b as *mut _ as *mut c_void,
                        &mut d_counts as *mut _ as *mut c_void,
                    ];
                    let rc = self.api.launch_kernel(
                        k_u32_scan, 1, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass6b.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_u32_scan_blocks failed {}", self.api.fmt_rc(rc)));
                    }

                    let mut n_arg6c = n_u32;
                    let mut max_fns_arg = max_fns;
                    let mut p_pass6c: [*mut c_void; 9] = [
                        &mut d_src as *mut _ as *mut c_void,
                        &mut d_st as *mut _ as *mut c_void,
                        &mut d_bdeltas as *mut _ as *mut c_void,
                        &mut d_blk_starts as *mut _ as *mut c_void,
                        &mut d_blk_ends as *mut _ as *mut c_void,
                        &mut n_arg6c as *mut _ as *mut c_void,
                        &mut d_starts as *mut _ as *mut c_void,
                        &mut d_ends as *mut _ as *mut c_void,
                        &mut max_fns_arg as *mut _ as *mut c_void,
                    ];
                    let rc = self.api.launch_kernel(
                        k_find_ordered, num_blocks, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass6c.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_find_fn_spans_ordered failed {}", self.api.fmt_rc(rc)));
                    }
                } else {
                    let mut n_arg6 = n_u32;
                    let mut max_fns_arg = max_fns;
                    let mut p_pass6: [*mut c_void; 8] = [
                        &mut d_src as *mut _ as *mut c_void,
                        &mut d_st as *mut _ as *mut c_void,
                        &mut d_bdeltas as *mut _ as *mut c_void,
                        &mut n_arg6 as *mut _ as *mut c_void,
                        &mut d_starts as *mut _ as *mut c_void,
                        &mut d_ends as *mut _ as *mut c_void,
                        &mut d_counts as *mut _ as *mut c_void,
                        &mut max_fns_arg as *mut _ as *mut c_void,
                    ];
                    let rc = self.api.launch_kernel(
                        k_find_fn_spans_legacy.unwrap(), num_blocks, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass6.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_find_fn_spans failed {}", self.api.fmt_rc(rc)));
                    }
                }

                self.api.synchronize().map_err(|e| format!("cuCtxSynchronize: {e}"))?;

                let mut counts = [0u32; 2];
                self.api.memcpy_dtoh(counts.as_mut_ptr() as *mut c_void, d_counts, counts_bytes).map_err(|e| format!("cuMemcpyDtoH(counts): {e}"))?;
                let start_count = counts[0];
                let end_count = counts[1];
                if start_count > max_fns || end_count > max_fns {
                    return Err(format!(
                        "fn span buffer overflow: starts={start_count}, ends={end_count}, max={max_fns}"
                    ));
                }
                if start_count == 0 {
                    return Ok(Vec::new());
                }

                let mut starts = vec![0u32; start_count as usize];
                let mut ends = vec![0u32; end_count as usize];
                self.api
                    .memcpy_dtoh(
                        starts.as_mut_ptr() as *mut c_void,
                        d_starts,
                        (start_count as usize) * core::mem::size_of::<u32>(),
                    )
                    .map_err(|e| format!("memcpyDtoH(fn_starts): {e}"))?;
                if end_count > 0 {
                    self.api
                        .memcpy_dtoh(
                            ends.as_mut_ptr() as *mut c_void,
                            d_ends,
                            (end_count as usize) * core::mem::size_of::<u32>(),
                        )
                        .map_err(|e| format!("memcpyDtoH(fn_ends): {e}"))?;
                }

                if ordered_kernels.is_none() {
                    starts.sort_unstable();
                    ends.sort_unstable();
                }

                let mut spans = Vec::with_capacity(starts.len());
                let mut ei = 0usize;
                for (si, &s) in starts.iter().enumerate() {
                    while ei < ends.len() && ends[ei] <= s {
                        ei += 1;
                    }
                    if ei >= ends.len() {
                        return Err(format!("unclosed top-level fn starting at byte {s}"));
                    }
                    let e = ends[ei];
                    if si + 1 < starts.len() && starts[si + 1] < e {
                        return Err(format!(
                            "overlapping top-level fn at byte {} before closing brace {}",
                            starts[si + 1],
                            e
                        ));
                    }
                    spans.push((s, e));
                    ei += 1;
                }
                Ok(spans)
            })();

            self.api.mem_free(d_buf);
            res
        }
    }

    /// Compile all functions in a `MirModule` in parallel on CUDA cores (1 thread per function).
    pub fn codegen_module_gpu(&self, module: &MirModule, abi: TargetAbi) -> Result<CodegenResult, String> {
        self.bind_current()?;
        let nf = module.funcs.len();
        if nf == 0 {
            return Ok(CodegenResult { abi, func_names: Vec::new(), metas: Vec::new(), code: Vec::new() });
        }
        let max_insts = module.funcs.iter().map(|f| f.inst_count).max().unwrap_or(1) as usize;
        let max_reg_count = module.funcs.iter().map(|f| f.reg_count).max().unwrap_or(0);
        let stride = if abi.is_mcu() {
            ((max_insts * 20 + 64 + 15) & !15) as u32
        } else {
            ((max_insts * 36 + 128 + 15) & !15) as u32
        };
        let use_small_kernel = max_reg_count <= 64 && stride <= u16::MAX as u32;
        let (kernel, kname) = match abi {
            TargetAbi::Riscv32Imac => (
                self.k_mir_riscv32.ok_or_else(|| "k_mir_to_riscv32 missing from GPU kernel binary".to_string())?,
                "k_mir_to_riscv32",
            ),
            TargetAbi::Thumbv7em | TargetAbi::Thumbv6m => (
                self.k_mir_thumbv7m.ok_or_else(|| "k_mir_to_thumbv7m missing from GPU kernel binary".to_string())?,
                "k_mir_to_thumbv7m",
            ),
            TargetAbi::XtensaEsp32s3 => (
                self.k_mir_xtensa.ok_or_else(|| "k_mir_to_xtensa missing from GPU kernel binary".to_string())?,
                "k_mir_to_xtensa",
            ),
            TargetAbi::Aarch64 => (
                self.k_mir_aarch64.ok_or_else(|| "k_mir_to_aarch64 missing from GPU kernel binary".to_string())?,
                "k_mir_to_aarch64",
            ),
            _ if use_small_kernel => (self.k_mir_x86_small, "k_mir_to_x86_64_small"),
            _ => (self.k_mir_x86, "k_mir_to_x86_64"),
        };
        let code_bytes = nf * stride as usize;
        let funcs_bytes = nf * core::mem::size_of::<MirFuncHeader>();
        let insts_bytes = module.insts.len().max(1) * core::mem::size_of::<MirInst>();
        let metas_bytes = nf * core::mem::size_of::<CodegenFuncMeta>();

        // Single contiguous device buffer: [funcs | insts | code | metas] (16-byte aligned)
        let off_insts = (funcs_bytes + 15) & !15;
        let off_code = (off_insts + insts_bytes + 15) & !15;
        let off_meta = (off_code + code_bytes + 15) & !15;
        let total_bytes = off_meta + metas_bytes;

        unsafe {
            let d_buf: CuDevicePtr = self.api.mem_alloc(total_bytes)?;

            let mut d_funcs = d_buf;
            let mut d_insts = d_buf + off_insts as u64;
            let mut d_code = d_buf + off_code as u64;
            let mut d_meta = d_buf + off_meta as u64;

            let res = (|| -> Result<CodegenResult, String> {
                self.api.memcpy_htod(d_funcs, module.funcs.as_ptr() as *const c_void, funcs_bytes).map_err(|e| format!("cuMemcpyHtoD(funcs): {e}"))?;
                if !module.insts.is_empty() {
                    self.api.memcpy_htod(d_insts, module.insts.as_ptr() as *const c_void, insts_bytes).map_err(|e| format!("cuMemcpyHtoD(insts): {e}"))?;
                }

                let mut nf_u32 = nf as u32;
                let mut abi_u32 = abi as u32;
                let mut stride_u32 = stride;
                let block_dim = 64u32;
                let blocks = (nf_u32 + block_dim - 1) / block_dim;
                let mut params: [*mut c_void; 7] = [
                    &mut d_funcs as *mut _ as *mut c_void,
                    &mut d_insts as *mut _ as *mut c_void,
                    &mut nf_u32 as *mut _ as *mut c_void,
                    &mut abi_u32 as *mut _ as *mut c_void,
                    &mut stride_u32 as *mut _ as *mut c_void,
                    &mut d_code as *mut _ as *mut c_void,
                    &mut d_meta as *mut _ as *mut c_void,
                ];
                let rc = self.api.launch_kernel(
                    kernel, blocks, 1, 1, block_dim, 1, 1,
                    0, core::ptr::null_mut(), params.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("{kname} failed {}", self.api.fmt_rc(rc)));
                }
                self.api.synchronize().map_err(|e| format!("cuCtxSynchronize: {e}"))?;

                let mut code = vec![0u8; code_bytes];
                let mut metas = vec![CodegenFuncMeta::default(); nf];
                self.api.memcpy_dtoh(code.as_mut_ptr() as *mut c_void, d_code, code_bytes).map_err(|e| format!("cuMemcpyDtoH(code): {e}"))?;
                self.api.memcpy_dtoh(metas.as_mut_ptr() as *mut c_void, d_meta, metas_bytes).map_err(|e| format!("cuMemcpyDtoH(metas): {e}"))?;

                let has_call = module.insts.iter().any(|ins| ins.op == 26);
                let final_code = if !abi.is_mcu() && !has_call && metas.iter().all(|m| m.status == 0) {
                    let est: usize = metas.iter().map(|m| ((m.code_len as usize) + 15) & !15).sum();
                    let mut packed = Vec::with_capacity(est);
                    for m in &mut metas {
                        while (packed.len() & 15) != 0 {
                            packed.push(0xCC);
                        }
                        let start = packed.len();
                        let old_off = m.code_offset as usize;
                        let len = m.code_len as usize;
                        let end = old_off.saturating_add(len).min(code.len());
                        packed.extend_from_slice(&code[old_off..end]);
                        m.code_offset = start as u32;
                    }
                    packed
                } else {
                    code
                };

                Ok(CodegenResult { abi, func_names: module.func_names.clone(), metas, code: final_code })
            })();

            self.api.mem_free(d_buf);
            res
        }
    }

    /// 100% VRAM-resident end-to-end GPU compilation pipeline:
    /// 1. 3-pass DFA lexer + 3-pass brace-depth `fn` span finder (`lex_ms`)
    /// 2. GPU per-function parser `k_parse_fns_gpu` (`parse_ms`, zero `MirInst` D2H/H2D)
    /// 3. GPU x86-64 codegen `k_mir_to_x86_64_small` back-to-back in VRAM (`cg_ms`)
    ///
    /// Returns `Ok(Some((res, lex_ms, parse_ms, cg_ms)))` when `k_parse_fns_gpu` and
    /// `k_mir_to_x86_64_small` succeed for all functions, or `Ok(None)` when any
    /// function uses constructs outside the GPU parser fast path (e.g. calls, `for`,
    /// `loop`, `> 16` locals, `> 64` vregs, or non-`fn` top-level blocks) so the
    /// caller can seamlessly fall back to `parse_source_from_fn_spans` + `codegen_module_gpu`.
    pub fn compile_source_gpu_e2e(
        &self,
        src: &[u8],
        abi: TargetAbi,
    ) -> Result<Option<(CodegenResult, f64, f64, f64)>, String> {
        let chunk_bytes = self.e2e_chunk_bytes(src.len());
        if chunk_bytes > 0 && src.len() > chunk_bytes {
            let k = src.len().div_ceil(chunk_bytes);
            if let Some(slices) = split_source_at_fn_boundaries(src, k) {
                if slices.len() > 1 {
                    if self.pipeline_enabled() {
                        return self.compile_source_gpu_e2e_pipelined(&slices, abi);
                    }
                    let mut shard_codes = Vec::with_capacity(slices.len());
                    let mut lex_sum = 0.0f64;
                    let mut parse_sum = 0.0f64;
                    let mut cg_sum = 0.0f64;
                    for slice in slices {
                        match self.compile_source_gpu_e2e_single(slice, abi, true)? {
                            Some((cr, l, p, c)) => {
                                lex_sum += l;
                                parse_sum += p;
                                cg_sum += c;
                                shard_codes.push(cr);
                            }
                            None => return Ok(None),
                        }
                    }
                    let merged = merge_codegen_results(abi, shard_codes);
                    return Ok(Some((merged, lex_sum, parse_sum, cg_sum)));
                }
            }
        }
        self.compile_source_gpu_e2e_single(src, abi, false)
    }

    fn e2e_kernels_available(&self) -> bool {
        self.k_brace_block_scan.is_some()
            && self.k_brace_scan_blocks.is_some()
            && self.k_fn_span_count_blocks.is_some()
            && self.k_u32_scan_blocks.is_some()
            && self.k_find_fn_spans_ordered.is_some()
            && self.k_parse_fns_gpu.is_some()
    }

    unsafe fn launch_chunk_lex<'a>(
        &'a self,
        slot: &mut PipelineSlot,
        src: &[u8],
        slot_budget: usize,
        is_chunked: bool,
    ) -> Result<InFlightLex<'a>, String> {
        let (
            Some(k_brace_block_scan),
            Some(k_brace_scan_blocks),
            Some(k_fn_span_count_blocks),
            Some(k_u32_scan_blocks),
            Some(k_find_fn_spans_ordered),
        ) = (
            self.k_brace_block_scan,
            self.k_brace_scan_blocks,
            self.k_fn_span_count_blocks,
            self.k_u32_scan_blocks,
            self.k_find_fn_spans_ordered,
        ) else {
            return Err("E2E lex kernels missing".into());
        };

        let t0 = std::time::Instant::now();
        let n = src.len();
        let n_u32 = n as u32;
        let num_blocks = (n_u32 + 1023) / 1024;
        let max_fns = ((n / 8) + 64).min(n.max(64)) as u32;

        // Buffer 1 (16-byte aligned):
        // [src | states | dfa_totals | brace_deltas | blk_starts | blk_ends | counts(2*u32) | fn_starts | fn_ends]
        let off_st = (n + 15) & !15;
        let off_totals = (off_st + n + 15) & !15;
        let totals_bytes = (num_blocks as usize) * 9;
        let off_bdeltas = (off_totals + totals_bytes + 15) & !15;
        let bdeltas_bytes = (num_blocks as usize) * core::mem::size_of::<i32>();
        let blk_cnt_bytes = (num_blocks as usize) * core::mem::size_of::<u32>();
        let off_blk_starts = (off_bdeltas + bdeltas_bytes + 15) & !15;
        let off_blk_ends = (off_blk_starts + blk_cnt_bytes + 15) & !15;
        let off_counts = (off_blk_ends + blk_cnt_bytes + 15) & !15;
        let counts_bytes = 2 * core::mem::size_of::<u32>();
        let off_starts = (off_counts + counts_bytes + 15) & !15;
        let spans_bytes = (max_fns as usize) * core::mem::size_of::<u32>();
        let off_ends = (off_starts + spans_bytes + 15) & !15;
        let lex_total_bytes = off_ends + spans_bytes;

        let t_alloc1 = std::time::Instant::now();
        let d_lex_buf: CuDevicePtr = unsafe {
            self.ensure_scratch_buf(
                &mut slot.lex_ptr,
                &mut slot.lex_cap,
                lex_total_bytes,
                is_chunked,
            )?
        };
        let alloc_ms = t_alloc1.elapsed().as_secs_f64() * 1000.0;

        let mut d_src = d_lex_buf;
        let mut d_st = d_lex_buf + off_st as u64;
        let mut d_totals = d_lex_buf + off_totals as u64;
        let mut d_bdeltas = d_lex_buf + off_bdeltas as u64;
        let mut d_blk_starts = d_lex_buf + off_blk_starts as u64;
        let mut d_blk_ends = d_lex_buf + off_blk_ends as u64;
        let mut d_counts = d_lex_buf + off_counts as u64;
        let mut d_starts = d_lex_buf + off_starts as u64;
        let mut d_ends = d_lex_buf + off_ends as u64;
        let stream = unsafe { self.ensure_slot_stream(slot) };

        let t_h2d1 = std::time::Instant::now();
        let src_reg = unsafe {
            PinnedHostRegGuard::try_register(
                &self.api,
                stream,
                src.as_ptr() as *mut c_void,
                n,
                self.host_register_enabled(),
                slot_budget,
            )
        };
        if src_reg.is_some() {
            unsafe {
                self.api
                    .memcpy_htod_async(d_src, src.as_ptr() as *const c_void, n, stream)
                    .map_err(|e| format!("memcpyHtoDAsync(src_zerocopy): {e}"))?;
            }
        } else if let Some(hbuf) = unsafe {
            self.ensure_pinned_host(
                &mut slot.host_ptr,
                &mut slot.host_cap,
                n,
                65_536,
                slot_budget,
                slot.host_code_cap,
            )
        } {
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr(), hbuf, n);
                self.api
                    .memcpy_htod_async(d_src, hbuf as *const c_void, n, stream)
                    .map_err(|e| format!("memcpyHtoDAsync(src_pinned): {e}"))?;
            }
        } else {
            unsafe {
                self.api
                    .memcpy_htod_async(d_src, src.as_ptr() as *const c_void, n, stream)
                    .map_err(|e| format!("memcpyHtoDAsync(src): {e}"))?;
            }
        }
        let h2d_ms = t_h2d1.elapsed().as_secs_f64() * 1000.0;

        let t_lex_k = std::time::Instant::now();

        // Pass 1: DFA block scan
        let mut n_arg1 = n_u32;
        let mut p_pass1: [*mut c_void; 3] = [
            &mut d_src as *mut _ as *mut c_void,
            &mut d_totals as *mut _ as *mut c_void,
            &mut n_arg1 as *mut _ as *mut c_void,
        ];
        let rc = unsafe {
            self.api.launch_kernel(
                self.k_dfa_block_scan, num_blocks, 1, 1, 256, 1, 1,
                0, stream, p_pass1.as_mut_ptr(), core::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("k_dfa_block_scan failed {}", self.api.fmt_rc(rc)));
        }

        // Pass 2: DFA block prefix scan
        if num_blocks > 1 {
            let mut nb_arg = num_blocks;
            let mut p_pass2: [*mut c_void; 2] = [
                &mut d_totals as *mut _ as *mut c_void,
                &mut nb_arg as *mut _ as *mut c_void,
            ];
            let rc = unsafe {
                self.api.launch_kernel(
                    self.k_dfa_scan_blocks, 1, 1, 1, 256, 1, 1,
                    0, stream, p_pass2.as_mut_ptr(), core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("k_dfa_scan_blocks failed {}", self.api.fmt_rc(rc)));
            }
        }

        // Pass 3+4: Fused DFA apply prefix + brace block net delta scan when available
        if let Some(k_fused) = self.k_dfa_apply_and_brace_scan {
            let mut n_arg34 = n_u32;
            let mut p_pass34: [*mut c_void; 5] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_totals as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut d_bdeltas as *mut _ as *mut c_void,
                &mut n_arg34 as *mut _ as *mut c_void,
            ];
            let rc = unsafe {
                self.api.launch_kernel(
                    k_fused, num_blocks, 1, 1, 256, 1, 1,
                    0, stream, p_pass34.as_mut_ptr(), core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("k_dfa_apply_and_brace_scan failed {}", self.api.fmt_rc(rc)));
            }
        } else {
            let mut n_arg3 = n_u32;
            let mut p_pass3: [*mut c_void; 4] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_totals as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut n_arg3 as *mut _ as *mut c_void,
            ];
            let rc = unsafe {
                self.api.launch_kernel(
                    self.k_dfa_apply_prefix, num_blocks, 1, 1, 256, 1, 1,
                    0, stream, p_pass3.as_mut_ptr(), core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("k_dfa_apply_prefix failed {}", self.api.fmt_rc(rc)));
            }

            let mut n_arg4 = n_u32;
            let mut p_pass4: [*mut c_void; 4] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut d_bdeltas as *mut _ as *mut c_void,
                &mut n_arg4 as *mut _ as *mut c_void,
            ];
            let rc = unsafe {
                self.api.launch_kernel(
                    k_brace_block_scan, num_blocks, 1, 1, 256, 1, 1,
                    0, stream, p_pass4.as_mut_ptr(), core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("k_brace_block_scan failed {}", self.api.fmt_rc(rc)));
            }
        }

        // Pass 5: Brace block prefix sum
        if num_blocks > 1 {
            let mut nb_arg5 = num_blocks;
            let mut p_pass5: [*mut c_void; 2] = [
                &mut d_bdeltas as *mut _ as *mut c_void,
                &mut nb_arg5 as *mut _ as *mut c_void,
            ];
            let rc = unsafe {
                self.api.launch_kernel(
                    k_brace_scan_blocks, 1, 1, 1, 256, 1, 1,
                    0, stream, p_pass5.as_mut_ptr(), core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("k_brace_scan_blocks failed {}", self.api.fmt_rc(rc)));
            }
        }

        // Pass 6a: Block-level top-level `fn` start & closing `}` count
        let mut n_arg6a = n_u32;
        let mut p_pass6a: [*mut c_void; 6] = [
            &mut d_src as *mut _ as *mut c_void,
            &mut d_st as *mut _ as *mut c_void,
            &mut d_bdeltas as *mut _ as *mut c_void,
            &mut n_arg6a as *mut _ as *mut c_void,
            &mut d_blk_starts as *mut _ as *mut c_void,
            &mut d_blk_ends as *mut _ as *mut c_void,
        ];
        let rc = unsafe {
            self.api.launch_kernel(
                k_fn_span_count_blocks, num_blocks, 1, 1, 256, 1, 1,
                0, stream, p_pass6a.as_mut_ptr(), core::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("k_fn_span_count_blocks failed {}", self.api.fmt_rc(rc)));
        }

        // Pass 6b: Single-block inclusive prefix sum of block counts -> d_counts[0..2]
        let mut nb_arg6b = num_blocks;
        let mut p_pass6b: [*mut c_void; 4] = [
            &mut d_blk_starts as *mut _ as *mut c_void,
            &mut d_blk_ends as *mut _ as *mut c_void,
            &mut nb_arg6b as *mut _ as *mut c_void,
            &mut d_counts as *mut _ as *mut c_void,
        ];
        let rc = unsafe {
            self.api.launch_kernel(
                k_u32_scan_blocks, 1, 1, 1, 256, 1, 1,
                0, stream, p_pass6b.as_mut_ptr(), core::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("k_u32_scan_blocks failed {}", self.api.fmt_rc(rc)));
        }

        // Pass 6c: Deterministic pre-sorted span emission directly into VRAM
        let mut n_arg6c = n_u32;
        let mut max_fns_arg = max_fns;
        let mut p_pass6c: [*mut c_void; 9] = [
            &mut d_src as *mut _ as *mut c_void,
            &mut d_st as *mut _ as *mut c_void,
            &mut d_bdeltas as *mut _ as *mut c_void,
            &mut d_blk_starts as *mut _ as *mut c_void,
            &mut d_blk_ends as *mut _ as *mut c_void,
            &mut n_arg6c as *mut _ as *mut c_void,
            &mut d_starts as *mut _ as *mut c_void,
            &mut d_ends as *mut _ as *mut c_void,
            &mut max_fns_arg as *mut _ as *mut c_void,
        ];
        let rc = unsafe {
            self.api.launch_kernel(
                k_find_fn_spans_ordered, num_blocks, 1, 1, 256, 1, 1,
                0, stream, p_pass6c.as_mut_ptr(), core::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("k_find_fn_spans_ordered failed {}", self.api.fmt_rc(rc)));
        }

        // Queue 8-byte counts D2H into slot.host_code_ptr (or boxed fallback so address stays stable across return!).
        let pinned_cnt = unsafe {
            self.ensure_pinned_host(
                &mut slot.host_code_ptr,
                &mut slot.host_code_cap,
                counts_bytes,
                0,
                slot_budget,
                slot.host_cap,
            )
        };
        let mut counts_fallback = Box::new([0u32; 2]);
        if let Some(hp) = pinned_cnt {
            unsafe {
                self.api
                    .memcpy_dtoh_async(hp as *mut c_void, d_counts, counts_bytes, stream)
                    .map_err(|e| format!("memcpyDtoHAsync(counts): {e}"))?;
            }
        } else {
            unsafe {
                self.api
                    .memcpy_dtoh_async(
                        counts_fallback.as_mut_ptr() as *mut c_void,
                        d_counts,
                        counts_bytes,
                        stream,
                    )
                    .map_err(|e| format!("memcpyDtoHAsync(counts): {e}"))?;
            }
        }

        Ok(InFlightLex {
            n,
            max_fns,
            d_src,
            d_starts,
            d_ends,
            pinned_cnt,
            counts_fallback,
            src_reg,
            alloc_ms,
            h2d_ms,
            t_lex_k,
            t0,
        })
    }

    unsafe fn finish_lex_and_launch_codegen(
        &self,
        slot: &mut PipelineSlot,
        mut lex: InFlightLex<'_>,
        abi: TargetAbi,
        slot_budget: usize,
        is_chunked: bool,
    ) -> Result<Option<InFlightCg>, String> {
        let Some(k_parse_fns_gpu) = self.k_parse_fns_gpu else {
            return Ok(None);
        };
        let stream = slot.stream;
        let counts_bytes = 2 * core::mem::size_of::<u32>();
        unsafe {
            self.api
                .stream_synchronize(stream)
                .map_err(|e| format!("streamSynchronize(lex): {e}"))?;
        }
        if let Some(mut g) = lex.src_reg.take() {
            g.mark_synced();
        }
        let mut counts = *lex.counts_fallback;
        if let Some(hp) = lex.pinned_cnt {
            unsafe {
                core::ptr::copy_nonoverlapping(hp, counts.as_mut_ptr() as *mut u8, counts_bytes);
            }
        }
        let lex_k_ms = lex.t_lex_k.elapsed().as_secs_f64() * 1000.0;

        let start_count = counts[0];
        let end_count = counts[1];
        if start_count == 0
            || start_count != end_count
            || start_count > lex.max_fns
            || end_count > lex.max_fns
        {
            return Ok(None);
        }
        let lex_ms = lex.t0.elapsed().as_secs_f64() * 1000.0;

        // Phase 2 + Phase 3: Fused back-to-back VRAM parse -> MIR opt -> x86-64 codegen
        let t1 = std::time::Instant::now();
        let nf = start_count as usize;
        let inst_stride = if nf <= 1024 {
            128u32
        } else {
            let avg_span = (lex.n as u32) / (nf as u32);
            ((avg_span / 4) + 24).clamp(48, 128)
        };
        let bytes_per_inst = if self.k_optimize_mir_gpu.is_some() { 12 } else { 18 };
        let code_stride = (((inst_stride * bytes_per_inst) + 128 + 15) & !15).min(65520);

        let funcs_bytes = nf * core::mem::size_of::<MirFuncHeader>();
        let insts_bytes = nf * (inst_stride as usize) * core::mem::size_of::<MirInst>();
        let code_bytes = nf * (code_stride as usize);
        let metas_bytes = nf * core::mem::size_of::<CodegenFuncMeta>();
        let starts_bytes = nf * core::mem::size_of::<u32>();

        let compact_kernels = match (
            self.k_compact_code_block_sums,
            self.k_compact_code_scan_blocks,
            self.k_compact_code_copy,
        ) {
            (Some(k1), Some(k2), Some(k3)) => Some((k1, k2, k3)),
            _ => None,
        };
        let compact_blocks = ((nf as u32) + 255) / 256;
        let compact_sums_bytes = if compact_kernels.is_some() {
            (compact_blocks as usize) * core::mem::size_of::<u32>()
        } else {
            0
        };
        let reuse_insts_for_compact = insts_bytes >= code_bytes;
        let extra_compact_code_bytes = if compact_kernels.is_some() && !reuse_insts_for_compact {
            code_bytes
        } else {
            0
        };

        let hdr_bytes = 2 * core::mem::size_of::<u32>();
        let off_funcs = 16usize;
        let off_insts = (off_funcs + funcs_bytes + 15) & !15;
        let off_code = (off_insts + insts_bytes + 15) & !15;
        let off_meta = (off_code + code_bytes + 15) & !15;
        let off_compact_sums = (off_meta + metas_bytes + 15) & !15;
        let off_compact_code = (off_compact_sums + compact_sums_bytes + 15) & !15;
        let cg_total_bytes = off_compact_code + extra_compact_code_bytes;

        let t_alloc2 = std::time::Instant::now();
        let d_cg_buf: CuDevicePtr = unsafe {
            self.ensure_scratch_buf(
                &mut slot.cg_ptr,
                &mut slot.cg_cap,
                cg_total_bytes,
                is_chunked,
            )?
        };
        let alloc_ms = lex.alloc_ms + t_alloc2.elapsed().as_secs_f64() * 1000.0;

        let d_cg_hdr = d_cg_buf;
        let mut d_fail = d_cg_buf;
        let mut d_compact_total = d_cg_buf + 4u64;
        let mut d_funcs = d_cg_buf + off_funcs as u64;
        let mut d_insts = d_cg_buf + off_insts as u64;
        let mut d_code = d_cg_buf + off_code as u64;
        let mut d_meta = d_cg_buf + off_meta as u64;
        let mut d_compact_sums = d_cg_buf + off_compact_sums as u64;
        let mut d_dst_code = if reuse_insts_for_compact {
            d_insts
        } else {
            d_cg_buf + off_compact_code as u64
        };

        unsafe {
            self.api
                .memset_zero_async(d_cg_hdr, hdr_bytes, stream)
                .map_err(|e| format!("memsetZeroAsync(cg_hdr): {e}"))?;
        }

        let t_cg_k = std::time::Instant::now();
        let mut d_src = lex.d_src;
        let mut d_starts = lex.d_starts;
        let mut d_ends = lex.d_ends;
        let mut nf_u32 = nf as u32;
        let mut inst_stride_arg = inst_stride;
        let block_dim = 64u32;
        let blocks = (nf_u32 + block_dim - 1) / block_dim;

        // 1. Parse directly from VRAM-resident pre-sorted (d_starts, d_ends)
        let mut p_parse: [*mut c_void; 8] = [
            &mut d_src as *mut _ as *mut c_void,
            &mut d_starts as *mut _ as *mut c_void,
            &mut d_ends as *mut _ as *mut c_void,
            &mut nf_u32 as *mut _ as *mut c_void,
            &mut inst_stride_arg as *mut _ as *mut c_void,
            &mut d_funcs as *mut _ as *mut c_void,
            &mut d_insts as *mut _ as *mut c_void,
            &mut d_fail as *mut _ as *mut c_void,
        ];
        let rc = unsafe {
            self.api.launch_kernel(
                k_parse_fns_gpu, blocks, 1, 1, block_dim, 1, 1,
                0, stream, p_parse.as_mut_ptr(), core::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("k_parse_fns_gpu failed {}", self.api.fmt_rc(rc)));
        }

        // 2. Back-to-back VRAM MIR optimizer
        if let Some(k_optimize_mir_gpu) = self.k_optimize_mir_gpu {
            let mut p_opt: [*mut c_void; 4] = [
                &mut d_funcs as *mut _ as *mut c_void,
                &mut d_insts as *mut _ as *mut c_void,
                &mut nf_u32 as *mut _ as *mut c_void,
                &mut inst_stride_arg as *mut _ as *mut c_void,
            ];
            let rc = unsafe {
                self.api.launch_kernel(
                    k_optimize_mir_gpu, blocks, 1, 1, block_dim, 1, 1,
                    0, stream, p_opt.as_mut_ptr(), core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("k_optimize_mir_gpu failed {}", self.api.fmt_rc(rc)));
            }
        }

        // 3. Back-to-back VRAM codegen (x86-64 / RV32IMAC / Thumb-2)
        let (cg_kernel, cg_kname) = match abi {
            TargetAbi::Riscv32Imac => match self.k_mir_riscv32 {
                Some(k) => (k, "k_mir_to_riscv32"),
                None => return Ok(None),
            },
            TargetAbi::Thumbv7em | TargetAbi::Thumbv6m => match self.k_mir_thumbv7m {
                Some(k) => (k, "k_mir_to_thumbv7m"),
                None => return Ok(None),
            },
            TargetAbi::XtensaEsp32s3 => match self.k_mir_xtensa {
                Some(k) => (k, "k_mir_to_xtensa"),
                None => return Ok(None),
            },
            TargetAbi::Aarch64 => match self.k_mir_aarch64 {
                Some(k) => (k, "k_mir_to_aarch64"),
                None => return Ok(None),
            },
            _ => (self.k_mir_x86_small, "k_mir_to_x86_64_small"),
        };
        let mut abi_u32 = abi as u32;
        let mut stride_u32 = code_stride;
        let mut p_cg: [*mut c_void; 7] = [
            &mut d_funcs as *mut _ as *mut c_void,
            &mut d_insts as *mut _ as *mut c_void,
            &mut nf_u32 as *mut _ as *mut c_void,
            &mut abi_u32 as *mut _ as *mut c_void,
            &mut stride_u32 as *mut _ as *mut c_void,
            &mut d_code as *mut _ as *mut c_void,
            &mut d_meta as *mut _ as *mut c_void,
        ];
        let rc = unsafe {
            self.api.launch_kernel(
                cg_kernel, blocks, 1, 1, block_dim, 1, 1,
                0, stream, p_cg.as_mut_ptr(), core::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("{cg_kname} failed {}", self.api.fmt_rc(rc)));
        }

        // 4. Back-to-back 2-pass VRAM code compaction
        if let Some((k_sums, k_scan, k_copy)) = compact_kernels {
            let mut p_csums: [*mut c_void; 3] = [
                &mut d_meta as *mut _ as *mut c_void,
                &mut nf_u32 as *mut _ as *mut c_void,
                &mut d_compact_sums as *mut _ as *mut c_void,
            ];
            let rc = unsafe {
                self.api.launch_kernel(
                    k_sums, compact_blocks, 1, 1, 256, 1, 1,
                    0, stream, p_csums.as_mut_ptr(), core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("k_compact_code_block_sums failed {}", self.api.fmt_rc(rc)));
            }

            let mut cb_arg = compact_blocks;
            let mut p_cscan: [*mut c_void; 3] = [
                &mut d_compact_sums as *mut _ as *mut c_void,
                &mut cb_arg as *mut _ as *mut c_void,
                &mut d_compact_total as *mut _ as *mut c_void,
            ];
            let rc = unsafe {
                self.api.launch_kernel(
                    k_scan, 1, 1, 1, 256, 1, 1,
                    0, stream, p_cscan.as_mut_ptr(), core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("k_compact_code_scan_blocks failed {}", self.api.fmt_rc(rc)));
            }

            let mut p_ccopy: [*mut c_void; 6] = [
                &mut d_code as *mut _ as *mut c_void,
                &mut stride_u32 as *mut _ as *mut c_void,
                &mut d_meta as *mut _ as *mut c_void,
                &mut d_compact_sums as *mut _ as *mut c_void,
                &mut nf_u32 as *mut _ as *mut c_void,
                &mut d_dst_code as *mut _ as *mut c_void,
            ];
            let rc = unsafe {
                self.api.launch_kernel(
                    k_copy, compact_blocks, 1, 1, 256, 1, 1,
                    0, stream, p_ccopy.as_mut_ptr(), core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("k_compact_code_copy failed {}", self.api.fmt_rc(rc)));
            }
        }

        // Batch [cg_hdr(8B), metas, starts] async D2H into slot.host_ptr
        // (heap-boxed fallbacks keep addresses stable when returned!).
        let h_off_metas = 16usize;
        let h_off_starts = (h_off_metas + metas_bytes + 15) & !15;
        let h_meta_total = h_off_starts + starts_bytes;
        let pinned_meta_base = unsafe {
            self.ensure_pinned_host(
                &mut slot.host_ptr,
                &mut slot.host_cap,
                h_meta_total,
                0,
                slot_budget,
                slot.host_code_cap,
            )
        };

        let mut hdr_fallback = Box::new([0u32; 2]);
        let mut metas_fallback: Vec<CodegenFuncMeta> = Vec::new();
        let mut starts_fallback: Vec<u32> = Vec::new();

        if let Some(hp) = pinned_meta_base {
            unsafe {
                self.api
                    .memcpy_dtoh_async(hp as *mut c_void, d_cg_hdr, hdr_bytes, stream)
                    .map_err(|e| format!("memcpyDtoHAsync(cg_hdr): {e}"))?;
                self.api
                    .memcpy_dtoh_async(hp.add(h_off_metas) as *mut c_void, d_meta, metas_bytes, stream)
                    .map_err(|e| format!("memcpyDtoHAsync(metas): {e}"))?;
                self.api
                    .memcpy_dtoh_async(hp.add(h_off_starts) as *mut c_void, d_starts, starts_bytes, stream)
                    .map_err(|e| format!("memcpyDtoHAsync(starts): {e}"))?;
            }
        } else {
            metas_fallback = vec![CodegenFuncMeta::default(); nf];
            starts_fallback = vec![0u32; nf];
            unsafe {
                self.api
                    .memcpy_dtoh_async(hdr_fallback.as_mut_ptr() as *mut c_void, d_cg_hdr, hdr_bytes, stream)
                    .map_err(|e| format!("memcpyDtoHAsync(cg_hdr): {e}"))?;
                self.api
                    .memcpy_dtoh_async(metas_fallback.as_mut_ptr() as *mut c_void, d_meta, metas_bytes, stream)
                    .map_err(|e| format!("memcpyDtoHAsync(metas): {e}"))?;
                self.api
                    .memcpy_dtoh_async(starts_fallback.as_mut_ptr() as *mut c_void, d_starts, starts_bytes, stream)
                    .map_err(|e| format!("memcpyDtoHAsync(starts): {e}"))?;
            }
        }

        let src_code_ptr = if compact_kernels.is_some() { d_dst_code } else { d_code };
        Ok(Some(InFlightCg {
            n: lex.n,
            nf,
            code_bytes,
            src_code_ptr,
            has_compact: compact_kernels.is_some(),
            h_off_metas,
            h_off_starts,
            pinned_meta_base,
            hdr_fallback,
            metas_fallback,
            starts_fallback,
            alloc_ms,
            h2d_ms: lex.h2d_ms,
            lex_k_ms,
            lex_ms,
            t1,
            t_cg_k,
        }))
    }

    unsafe fn finish_chunk_codegen(
        &self,
        slot: &mut PipelineSlot,
        cg: InFlightCg,
        src: &[u8],
        abi: TargetAbi,
        slot_budget: usize,
        prof: bool,
    ) -> Result<Option<(CodegenResult, f64, f64, f64)>, String> {
        let stream = slot.stream;
        unsafe {
            self.api
                .stream_synchronize(stream)
                .map_err(|e| format!("streamSynchronize(e2e): {e}"))?;
        }
        let cg_k_ms = cg.t_cg_k.elapsed().as_secs_f64() * 1000.0;
        let t_d2h2 = std::time::Instant::now();

        let (fail_flag, total_compact_bytes) = if let Some(hp) = cg.pinned_meta_base {
            unsafe {
                let hdr_ptr = hp as *const u32;
                (*hdr_ptr, *hdr_ptr.add(1))
            }
        } else {
            (cg.hdr_fallback[0], cg.hdr_fallback[1])
        };
        if fail_flag != 0 {
            return Ok(None);
        }

        let metas = if let Some(hp) = cg.pinned_meta_base {
            let mut m = Vec::with_capacity(cg.nf);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    hp.add(cg.h_off_metas) as *const CodegenFuncMeta,
                    m.as_mut_ptr(),
                    cg.nf,
                );
                m.set_len(cg.nf);
            }
            m
        } else {
            cg.metas_fallback
        };
        if metas.iter().any(|m| m.status != 0) {
            return Ok(None);
        }

        let copy_len = if cg.has_compact {
            let compact_len = total_compact_bytes as usize;
            if compact_len > cg.code_bytes {
                return Err(format!(
                    "compact_len ({compact_len}) exceeds code_bytes ({})",
                    cg.code_bytes
                ));
            }
            compact_len
        } else {
            cg.code_bytes
        };

        // Allocate uninitialized output Vec (skips zero-fill of tens of MB before DMA!).
        let mut code: Vec<u8> = Vec::with_capacity(copy_len);
        unsafe {
            code.set_len(copy_len);
        }

        let mut code_reg = if copy_len > 0 {
            unsafe {
                PinnedHostRegGuard::try_register(
                    &self.api,
                    stream,
                    code.as_mut_ptr() as *mut c_void,
                    copy_len,
                    self.host_register_enabled(),
                    slot_budget,
                )
            }
        } else {
            None
        };
        let pinned_code = if copy_len > 0 && code_reg.is_none() {
            unsafe {
                self.ensure_pinned_host(
                    &mut slot.host_code_ptr,
                    &mut slot.host_code_cap,
                    copy_len,
                    65_536,
                    slot_budget,
                    slot.host_cap,
                )
            }
        } else {
            None
        };

        if copy_len > 0 {
            if code_reg.is_some() {
                unsafe {
                    self.api
                        .memcpy_dtoh_async(
                            code.as_mut_ptr() as *mut c_void,
                            cg.src_code_ptr,
                            copy_len,
                            stream,
                        )
                        .map_err(|e| format!("memcpyDtoHAsync(code_zerocopy): {e}"))?;
                }
            } else if let Some(hcode) = pinned_code {
                unsafe {
                    self.api
                        .memcpy_dtoh_async(hcode as *mut c_void, cg.src_code_ptr, copy_len, stream)
                        .map_err(|e| format!("memcpyDtoHAsync(code_pinned): {e}"))?;
                }
            } else {
                unsafe {
                    self.api
                        .memcpy_dtoh_async(
                            code.as_mut_ptr() as *mut c_void,
                            cg.src_code_ptr,
                            copy_len,
                            stream,
                        )
                        .map_err(|e| format!("memcpyDtoHAsync(code): {e}"))?;
                }
            }
        }

        // Overlap parallel CPU function-name extraction with async code D2H DMA!
        let starts_slice: &[u32] = if let Some(hp) = cg.pinned_meta_base {
            unsafe { core::slice::from_raw_parts(hp.add(cg.h_off_starts) as *const u32, cg.nf) }
        } else {
            &cg.starts_fallback
        };
        let Some(func_names) = extract_fn_names_parallel(src, starts_slice) else {
            if copy_len > 0 {
                unsafe {
                    let _ = self.api.stream_synchronize(stream);
                }
                if let Some(mut g) = code_reg.take() {
                    g.mark_synced();
                }
            }
            return Ok(None);
        };

        if copy_len > 0 {
            unsafe {
                self.api
                    .stream_synchronize(stream)
                    .map_err(|e| format!("streamSynchronize(code_d2h): {e}"))?;
            }
            if let Some(mut g) = code_reg.take() {
                g.mark_synced();
            } else if let Some(hcode) = pinned_code {
                unsafe {
                    core::ptr::copy_nonoverlapping(hcode, code.as_mut_ptr(), copy_len);
                }
            }
        }

        let d2h_ms = t_d2h2.elapsed().as_secs_f64() * 1000.0;
        let cg_ms = cg.t1.elapsed().as_secs_f64() * 1000.0;
        if prof {
            eprintln!(
                "[gpurustc PROFILE] backend={} op=e2e n={}B nf={} | alloc={:.2}ms h2d={:.2}ms lex_k={:.2}ms cg_k={cg_k_ms:.2}ms d2h={d2h_ms:.2}ms",
                self.backend.as_str(),
                cg.n,
                cg.nf,
                cg.alloc_ms,
                cg.h2d_ms,
                cg.lex_k_ms
            );
        }

        Ok(Some((
            CodegenResult {
                abi,
                func_names,
                metas,
                code,
            },
            cg.lex_ms,
            0.0,
            cg_ms,
        )))
    }

    fn compile_source_gpu_e2e_single(
        &self,
        src: &[u8],
        abi: TargetAbi,
        is_chunked: bool,
    ) -> Result<Option<(CodegenResult, f64, f64, f64)>, String> {
        self.bind_current()?;
        if src.is_empty() {
            return Ok(Some((
                CodegenResult {
                    abi,
                    func_names: Vec::new(),
                    metas: Vec::new(),
                    code: Vec::new(),
                },
                0.0,
                0.0,
                0.0,
            )));
        }
        if !self.e2e_kernels_available() {
            return Ok(None);
        }
        let prof = profile_enabled();
        let slot_budget = self.ram_budget.pinned_budget_bytes;
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut guard.slots[0];
        unsafe {
            let lex = self.launch_chunk_lex(slot, src, slot_budget, is_chunked)?;
            let Some(cg) =
                self.finish_lex_and_launch_codegen(slot, lex, abi, slot_budget, is_chunked)?
            else {
                return Ok(None);
            };
            self.finish_chunk_codegen(slot, cg, src, abi, slot_budget, prof)
        }
    }

    /// 2-stream double-buffered chunk pipeline overlapping H2D + lex of chunk `i + 1`
    /// with codegen + D2H + parallel CPU name extraction of chunk `i`.
    fn compile_source_gpu_e2e_pipelined(
        &self,
        slices: &[&[u8]],
        abi: TargetAbi,
    ) -> Result<Option<(CodegenResult, f64, f64, f64)>, String> {
        self.bind_current()?;
        if !self.e2e_kernels_available() {
            return Ok(None);
        }
        let prof = profile_enabled();
        let slot_budget = (self.ram_budget.pinned_budget_bytes / 2).max(262_144);
        let t_wall = std::time::Instant::now();
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let [slot0, slot1] = &mut guard.slots;

        let res = (|| -> Result<Option<(CodegenResult, f64, f64, f64)>, String> {
            let mut shard_codes = Vec::with_capacity(slices.len());
            let mut lex_sum = 0.0f64;
            let mut cur_lex: Option<InFlightLex<'_>> =
                Some(unsafe { self.launch_chunk_lex(slot0, slices[0], slot_budget, true)? });

            for i in 0..slices.len() {
                let lex = cur_lex.take().expect("cur_lex always populated for chunk i");
                let (cur_slot, next_slot) = if (i & 1) == 0 {
                    (&mut *slot0, &mut *slot1)
                } else {
                    (&mut *slot1, &mut *slot0)
                };

                let Some(cg) = (unsafe {
                    self.finish_lex_and_launch_codegen(cur_slot, lex, abi, slot_budget, true)?
                }) else {
                    return Ok(None);
                };

                // Kick off H2D + lex for chunk i+1 on the opposite stream BEFORE waiting on D2H of chunk i.
                if i + 1 < slices.len() {
                    cur_lex = Some(unsafe {
                        self.launch_chunk_lex(next_slot, slices[i + 1], slot_budget, true)?
                    });
                }

                let Some((cr, l_ms, _, _)) = (unsafe {
                    self.finish_chunk_codegen(cur_slot, cg, slices[i], abi, slot_budget, prof)?
                }) else {
                    return Ok(None);
                };
                lex_sum += l_ms;
                shard_codes.push(cr);
            }

            let merged = merge_codegen_results(abi, shard_codes);
            let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            let lex_ms = lex_sum.min(wall_ms);
            let cg_ms = (wall_ms - lex_ms).max(0.0);
            Ok(Some((merged, lex_ms, 0.0, cg_ms)))
        })();

        // Ensure both streams finish before returning on early error / None fallback.
        if !matches!(res, Ok(Some(_))) {
            unsafe {
                if !slot0.stream.is_null() {
                    let _ = self.api.stream_synchronize(slot0.stream);
                }
                if !slot1.stream.is_null() {
                    let _ = self.api.stream_synchronize(slot1.stream);
                }
            }
        }
        res
    }
}

struct InFlightLex<'a> {
    n: usize,
    max_fns: u32,
    d_src: CuDevicePtr,
    d_starts: CuDevicePtr,
    d_ends: CuDevicePtr,
    pinned_cnt: Option<*mut u8>,
    counts_fallback: Box<[u32; 2]>,
    src_reg: Option<PinnedHostRegGuard<'a>>,
    alloc_ms: f64,
    h2d_ms: f64,
    t_lex_k: std::time::Instant,
    t0: std::time::Instant,
}

struct InFlightCg {
    n: usize,
    nf: usize,
    code_bytes: usize,
    src_code_ptr: CuDevicePtr,
    has_compact: bool,
    h_off_metas: usize,
    h_off_starts: usize,
    pinned_meta_base: Option<*mut u8>,
    hdr_fallback: Box<[u32; 2]>,
    metas_fallback: Vec<CodegenFuncMeta>,
    starts_fallback: Vec<u32>,
    alloc_ms: f64,
    h2d_ms: f64,
    lex_k_ms: f64,
    lex_ms: f64,
    t1: std::time::Instant,
    t_cg_k: std::time::Instant,
}

#[inline]
fn extract_fn_name_from_start(src: &[u8], start: u32) -> Option<String> {
    let mut i = (start as usize).checked_add(2)?;
    let n = src.len();
    loop {
        while i < n && matches!(src[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0C) {
            i += 1;
        }
        if i + 1 < n && src[i] == b'/' && src[i + 1] == b'/' {
            i += 2;
            while i < n && src[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < n && src[i] == b'/' && src[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(src[i] == b'*' && src[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(n);
            continue;
        }
        break;
    }
    let name_start = i;
    while i < n && (src[i].is_ascii_alphanumeric() || src[i] == b'_') {
        i += 1;
    }
    if i == name_start {
        return None;
    }
    core::str::from_utf8(&src[name_start..i])
        .ok()
        .map(|s| s.to_owned())
}

fn extract_fn_names_parallel(src: &[u8], starts: &[u32]) -> Option<Vec<String>> {
    let nf = starts.len();
    if nf < 8_192 {
        let mut names = Vec::with_capacity(nf);
        for &s in starts {
            names.push(extract_fn_name_from_start(src, s)?);
        }
        return Some(names);
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8);
    if workers <= 1 {
        let mut names = Vec::with_capacity(nf);
        for &s in starts {
            names.push(extract_fn_name_from_start(src, s)?);
        }
        return Some(names);
    }
    let chunk = nf.div_ceil(workers);
    let parts: Vec<Option<Vec<String>>> = std::thread::scope(|sc| {
        let handles: Vec<_> = starts
            .chunks(chunk)
            .map(|sl| {
                sc.spawn(move || {
                    let mut out = Vec::with_capacity(sl.len());
                    for &s in sl {
                        out.push(extract_fn_name_from_start(src, s)?);
                    }
                    Some(out)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().ok().flatten()).collect()
    });
    let mut all = Vec::with_capacity(nf);
    for part in parts {
        all.extend(part?);
    }
    Some(all)
}

impl Drop for GpuCompilerContext {
    fn drop(&mut self) {
        unsafe {
            let need_bind = self
                .scratch
                .lock()
                .map(|s| {
                    s.slots.iter().any(|slot| {
                        !slot.stream.is_null()
                            || slot.lex_ptr != 0
                            || slot.cg_ptr != 0
                            || slot.host_ptr != 0
                            || slot.host_code_ptr != 0
                    })
                })
                .unwrap_or(false);
            if need_bind {
                let _ = self.api.bind_device(self.ctx, self.device_index);
            }
            if let Ok(mut state) = self.scratch.lock() {
                for slot in &mut state.slots {
                    if !slot.stream.is_null() {
                        let _ = self.api.stream_synchronize(slot.stream);
                        self.api.stream_destroy(slot.stream);
                        slot.stream = core::ptr::null_mut();
                    }
                    if slot.lex_ptr != 0 {
                        self.api.mem_free(slot.lex_ptr);
                        slot.lex_ptr = 0;
                        slot.lex_cap = 0;
                    }
                    if slot.cg_ptr != 0 {
                        self.api.mem_free(slot.cg_ptr);
                        slot.cg_ptr = 0;
                        slot.cg_cap = 0;
                    }
                    if slot.host_ptr != 0 {
                        self.api.host_free_pinned(slot.host_ptr);
                        slot.host_ptr = 0;
                        slot.host_cap = 0;
                    }
                    if slot.host_code_ptr != 0 {
                        self.api.host_free_pinned(slot.host_code_ptr);
                        slot.host_code_ptr = 0;
                        slot.host_code_cap = 0;
                    }
                }
            }
            self.api.unload_and_destroy(self.ctx, self.module, self.device_index);
        }
    }
}

/// Parse a user GPU selector string (`""`, `"auto"`, `"all"`, `"0"`, `"0,1"`, `"1,0,1"`)
/// into deduplicated device indices in order, validating `0 <= idx < available`.
pub(crate) fn parse_gpu_spec(gpu_spec: &str, available: i32) -> Result<Vec<i32>, String> {
    if available <= 0 {
        return Err(format!("no CUDA GPU available (available={available})"));
    }
    let trimmed = gpu_spec.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.eq_ignore_ascii_case("all")
    {
        return Ok((0..available).collect());
    }
    let mut indices = Vec::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            return Err(format!("invalid GPU spec {gpu_spec:?}: empty device index"));
        }
        let idx: i32 = tok.parse().map_err(|_| {
            format!("invalid GPU spec {gpu_spec:?}: {tok:?} is not a valid device index")
        })?;
        if idx < 0 || idx >= available {
            return Err(format!(
                "GPU index {idx} out of range (available: 0..{available})"
            ));
        }
        if !indices.contains(&idx) {
            indices.push(idx);
        }
    }
    if indices.is_empty() {
        return Err(format!("invalid GPU spec {gpu_spec:?}: no device indices specified"));
    }
    Ok(indices)
}

#[inline]
fn is_top_level_fn_line_start(src: &[u8], pos: usize) -> bool {
    pos > 0
        && pos < src.len()
        && src[pos - 1] == b'\n'
        && (src[pos..].starts_with(b"pub fn ") || src[pos..].starts_with(b"fn "))
}

/// Split Rust source bytes into `k` contiguous slices at top-level `\npub fn ` or `\nfn `
/// boundaries near `i * src.len() / k` (`i = 1..k`).
/// Returns `None` if `k - 1` strictly ordered boundaries cannot be found.
pub(crate) fn split_source_at_fn_boundaries(src: &[u8], k: usize) -> Option<Vec<&[u8]>> {
    if k <= 1 {
        return Some(vec![src]);
    }
    let n = src.len();
    if n == 0 {
        return None;
    }

    let window = (n / k).max(1);
    let mut splits = Vec::with_capacity(k - 1);
    let mut prev = 0usize;

    for i in 1..k {
        let target = (i.saturating_mul(n)) / k;
        let lo = (prev + 1).max(target.saturating_sub(window));
        let hi = (n - 1).min(target.saturating_add(window));
        if lo > hi {
            return None;
        }
        let max_d = target.saturating_sub(lo).max(hi.saturating_sub(target));
        let mut found = None;
        for d in 0..=max_d {
            if d == 0 {
                if target >= lo && target <= hi && is_top_level_fn_line_start(src, target) {
                    found = Some(target);
                    break;
                }
                continue;
            }
            if target >= d {
                let back = target - d;
                if back >= lo && back <= hi && is_top_level_fn_line_start(src, back) {
                    found = Some(back);
                    break;
                }
            }
            if let Some(fwd) = target.checked_add(d) {
                if fwd >= lo && fwd <= hi && is_top_level_fn_line_start(src, fwd) {
                    found = Some(fwd);
                    break;
                }
            }
        }
        let pos = found?;
        splits.push(pos);
        prev = pos;
    }

    let mut shards = Vec::with_capacity(k);
    let mut start = 0usize;
    for end in splits {
        shards.push(&src[start..end]);
        start = end;
    }
    shards.push(&src[start..]);
    Some(shards)
}

fn merge_codegen_results(abi: TargetAbi, shard_results: Vec<CodegenResult>) -> CodegenResult {
    let total_fns: usize = shard_results.iter().map(|r| r.metas.len()).sum();
    let total_code: usize = shard_results.iter().map(|r| (r.code.len() + 15) & !15).sum();
    let mut func_names = Vec::with_capacity(total_fns);
    let mut metas = Vec::with_capacity(total_fns);
    let mut code = Vec::with_capacity(total_code);

    let last_idx = shard_results.len().saturating_sub(1);
    for (i, shard_res) in shard_results.into_iter().enumerate() {
        let base = code.len() as u32;
        for mut meta in shard_res.metas {
            meta.code_offset += base;
            metas.push(meta);
        }
        code.extend_from_slice(&shard_res.code);
        if i < last_idx {
            let pad = (16 - (code.len() % 16)) % 16;
            if pad > 0 {
                let pad_byte = if abi.is_mcu() { 0u8 } else { 0xCCu8 };
                code.resize(code.len() + pad, pad_byte);
            }
        }
        func_names.extend(shard_res.func_names);
    }

    CodegenResult { abi, func_names, metas, code }
}

struct ExclusiveCtx<'a>(&'a GpuCompilerContext);

impl<'a> ExclusiveCtx<'a> {
    #[inline]
    fn get(&self) -> &'a GpuCompilerContext {
        self.0
    }
}

// SAFETY: `GpuCompilerContext` is `Send + !Sync`, so `GpuCompilerPool` is `!Sync`.
// Within `&self` pool methods no other thread holds `&GpuCompilerPool`, and each
// scoped worker receives a unique `contexts[i]` reference and calls `bind_current()`.
unsafe impl Send for ExclusiveCtx<'_> {}

/// Multi-GPU compiler pool holding one isolated `GpuCompilerContext` per selected device.
pub struct GpuCompilerPool {
    contexts: Vec<GpuCompilerContext>,
}

impl GpuCompilerPool {
    /// Discover CUDA devices, parse `gpu_spec`, and initialize one `GpuCompilerContext`
    /// per selected device (in parallel when multiple devices are selected).
    pub fn try_new(kernel_path: &Path, gpu_spec: &str) -> Result<Self, String> {
        Self::try_new_with_backend(kernel_path, gpu_spec, GpuBackend::Cuda)
    }

    /// Discover devices for the specified `backend` (`Auto`, `Cuda`, or `Hip`),
    /// parse `gpu_spec`, and initialize one `GpuCompilerContext` per selected device.
    pub fn try_new_with_backend(
        kernel_path: &Path,
        gpu_spec: &str,
        backend: GpuBackend,
    ) -> Result<Self, String> {
        let (active, available) = GpuCompilerContext::device_count_for(backend)?;
        let resolved_backend = match active {
            ActiveGpuBackend::Cuda => GpuBackend::Cuda,
            ActiveGpuBackend::Hip => GpuBackend::Hip,
        };
        let indices = parse_gpu_spec(gpu_spec, available)?;
        if indices.len() == 1 {
            let ctx = GpuCompilerContext::try_new_on_device_with_backend(
                kernel_path,
                indices[0],
                resolved_backend,
            )?;
            return Ok(Self { contexts: vec![ctx] });
        }
        let results: Vec<Result<GpuCompilerContext, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = indices
                .iter()
                .map(|&idx| {
                    s.spawn(move || {
                        GpuCompilerContext::try_new_on_device_with_backend(
                            kernel_path,
                            idx,
                            resolved_backend,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err("GPU init thread panicked".into())))
                .collect()
        });
        let mut contexts = Vec::with_capacity(results.len());
        let gpu_count = results.len();
        for r in results {
            let mut ctx = r?;
            ctx.set_ram_budget_for_pool(gpu_count);
            contexts.push(ctx);
        }
        Ok(Self { contexts })
    }

    /// Select the active GPU backend (`Auto` tries CUDA first, then AMD HIP) using the
    /// matching kernel bundle (`cuda_kernel` for `.fatbin`/`.ptx`, `hip_kernel` for `.hsaco`).
    pub fn try_new_auto(
        cuda_kernel: Option<&Path>,
        hip_kernel: Option<&Path>,
        gpu_spec: &str,
        backend: GpuBackend,
    ) -> Result<Self, String> {
        let (active, _) = GpuCompilerContext::device_count_for(backend)?;
        match active {
            ActiveGpuBackend::Cuda => {
                let kp = cuda_kernel.ok_or_else(|| {
                    "CUDA GPU detected but gpurustc_kernels.fatbin/.ptx not found".to_string()
                })?;
                Self::try_new_with_backend(kp, gpu_spec, GpuBackend::Cuda)
            }
            ActiveGpuBackend::Hip => {
                let kp = hip_kernel.ok_or_else(|| {
                    "AMD HIP GPU detected but gpurustc_kernels.hsaco not found (run scripts/build_hip_kernels.sh)".to_string()
                })?;
                Self::try_new_with_backend(kp, gpu_spec, GpuBackend::Hip)
            }
        }
    }

    pub fn backend(&self) -> ActiveGpuBackend {
        self.contexts[0].backend
    }

    pub fn device_count(&self) -> usize {
        self.contexts.len()
    }

    pub fn primary(&self) -> &GpuCompilerContext {
        &self.contexts[0]
    }

    pub fn contexts(&self) -> &[GpuCompilerContext] {
        &self.contexts
    }

    pub fn into_contexts(self) -> Vec<GpuCompilerContext> {
        self.contexts
    }

    pub fn label(&self) -> String {
        if self.contexts.len() == 1 {
            return self.contexts[0].device_name.clone();
        }
        let first = &self.contexts[0].device_name;
        if self.contexts.iter().all(|c| &c.device_name == first) {
            format!("{}x {first}", self.contexts.len())
        } else {
            self.contexts
                .iter()
                .map(|c| c.device_name.as_str())
                .collect::<Vec<_>>()
                .join(" + ")
        }
    }

    /// Compile Rust source across all pool GPUs concurrently when `len >= 256 KB` and
    /// clean top-level `fn` shard boundaries exist; otherwise delegates to device 0.
    pub fn compile_source_multi_gpu_e2e(
        &self,
        src: &[u8],
        abi: TargetAbi,
    ) -> Result<Option<(CodegenResult, f64, f64, f64)>, String> {
        if self.contexts.len() == 1 || src.len() < 262_144 {
            return self.contexts[0].compile_source_gpu_e2e(src, abi);
        }
        let Some(shards) = split_source_at_fn_boundaries(src, self.contexts.len()) else {
            return self.contexts[0].compile_source_gpu_e2e(src, abi);
        };

        let t_wall = std::time::Instant::now();
        let results: Vec<Result<Option<(CodegenResult, f64, f64, f64)>, String>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = self
                    .contexts
                    .iter()
                    .zip(shards.iter())
                    .map(|(ctx, &shard)| {
                        let ectx = ExclusiveCtx(ctx);
                        s.spawn(move || ectx.get().compile_source_gpu_e2e(shard, abi))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err("multi-GPU compile thread panicked".into()))
                    })
                    .collect()
            });

        let mut shard_codes = Vec::with_capacity(results.len());
        let mut max_lex_ms = 0.0f64;
        for r in results {
            match r? {
                Some((cr, lex_ms, _parse_ms, _cg_ms)) => {
                    if lex_ms > max_lex_ms {
                        max_lex_ms = lex_ms;
                    }
                    shard_codes.push(cr);
                }
                None => return Ok(None),
            }
        }
        let merged = merge_codegen_results(abi, shard_codes);
        let total_wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        let lex_ms = max_lex_ms.min(total_wall_ms);
        let cg_ms = (total_wall_ms - lex_ms).max(0.0);
        Ok(Some((merged, lex_ms, 0.0, cg_ms)))
    }

    /// Run `corpus_stats_only_gpu` across pool GPUs concurrently and sum `[tokens, fn, struct, impl]`.
    pub fn corpus_stats_multi_gpu(&self, shards: &[Vec<u8>]) -> Result<[u64; 4], String> {
        if shards.is_empty() {
            return Ok([0; 4]);
        }
        let workers = self.contexts.len().min(shards.len());
        if workers == 1 {
            let mut total = [0u64; 4];
            for shard in shards {
                let s = self.contexts[0].corpus_stats_only_gpu(shard)?;
                for j in 0..4 {
                    total[j] += s[j];
                }
            }
            return Ok(total);
        }

        let results: Vec<Result<[u64; 4], String>> = std::thread::scope(|s| {
            let handles: Vec<_> = self.contexts[..workers]
                .iter()
                .enumerate()
                .map(|(w, ctx)| {
                    let ectx = ExclusiveCtx(ctx);
                    s.spawn(move || {
                        let mut acc = [0u64; 4];
                        let mut i = w;
                        while i < shards.len() {
                            let st = ectx.get().corpus_stats_only_gpu(&shards[i])?;
                            for j in 0..4 {
                                acc[j] += st[j];
                            }
                            i += workers;
                        }
                        Ok(acc)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("multi-GPU corpus stats thread panicked".into()))
                })
                .collect()
        });

        let mut total = [0u64; 4];
        for r in results {
            let st = r?;
            for j in 0..4 {
                total[j] += st[j];
            }
        }
        Ok(total)
    }

    /// Run `corpus_lex_and_count_gpu` across pool GPUs concurrently, returning results
    /// strictly in the original `shards` order `0..shards.len()`.
    pub fn corpus_lex_and_count_multi_gpu(
        &self,
        shards: &[Vec<u8>],
    ) -> Result<Vec<(Vec<u8>, [u64; 4])>, String> {
        if shards.is_empty() {
            return Ok(Vec::new());
        }
        let workers = self.contexts.len().min(shards.len());
        if workers == 1 {
            let mut out = Vec::with_capacity(shards.len());
            for shard in shards {
                out.push(self.contexts[0].corpus_lex_and_count_gpu(shard)?);
            }
            return Ok(out);
        }

        let results: Vec<Result<Vec<(usize, (Vec<u8>, [u64; 4]))>, String>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = self.contexts[..workers]
                    .iter()
                    .enumerate()
                    .map(|(w, ctx)| {
                        let ectx = ExclusiveCtx(ctx);
                        s.spawn(move || {
                            let mut local = Vec::new();
                            let mut i = w;
                            while i < shards.len() {
                                let res = ectx.get().corpus_lex_and_count_gpu(&shards[i])?;
                                local.push((i, res));
                                i += workers;
                            }
                            Ok(local)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err("multi-GPU corpus lex thread panicked".into())
                        })
                    })
                    .collect()
            });

        let mut ordered: Vec<Option<(Vec<u8>, [u64; 4])>> =
            (0..shards.len()).map(|_| None).collect();
        for r in results {
            for (idx, val) in r? {
                ordered[idx] = Some(val);
            }
        }
        ordered
            .into_iter()
            .enumerate()
            .map(|(i, opt)| opt.ok_or_else(|| format!("missing multi-GPU shard result {i}")))
            .collect()
    }

    /// Codegen a `MirModule` across pool GPUs concurrently when `funcs.len() >= 128`
    /// and the module contains no `MirOp::Call` (`op == 26`); otherwise delegates to device 0.
    pub fn codegen_module_multi_gpu(
        &self,
        module: &MirModule,
        abi: TargetAbi,
    ) -> Result<CodegenResult, String> {
        if self.contexts.len() == 1
            || module.funcs.len() < 128
            || module.insts.iter().any(|ins| ins.op == 26)
        {
            return self.contexts[0].codegen_module_gpu(module, abi);
        }

        let k = self.contexts.len();
        let nf = module.funcs.len();
        let base_chunk = nf / k;
        let rem = nf % k;
        let mut sub_modules = Vec::with_capacity(k);
        let mut cursor = 0usize;
        for i in 0..k {
            let len = base_chunk + usize::from(i < rem);
            let end = cursor + len;
            let mut funcs = Vec::with_capacity(len);
            let mut insts = Vec::new();
            let mut func_names = Vec::with_capacity(len);
            for fi in cursor..end {
                let mut hdr = module.funcs[fi];
                let src_start = hdr.inst_offset as usize;
                let src_end = src_start.saturating_add(hdr.inst_count as usize);
                if src_end > module.insts.len() {
                    return Err(format!(
                        "function {fi} inst slice {src_start}..{src_end} out of bounds (len={})",
                        module.insts.len()
                    ));
                }
                hdr.inst_offset = insts.len() as u32;
                insts.extend_from_slice(&module.insts[src_start..src_end]);
                funcs.push(hdr);
                func_names.push(module.func_names.get(fi).cloned().unwrap_or_default());
            }
            sub_modules.push(MirModule { func_names, funcs, insts });
            cursor = end;
        }

        let results: Vec<Result<CodegenResult, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = self
                .contexts
                .iter()
                .zip(sub_modules.iter())
                .map(|(ctx, sub_mod)| {
                    let ectx = ExclusiveCtx(ctx);
                    s.spawn(move || ectx.get().codegen_module_gpu(sub_mod, abi))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("multi-GPU codegen thread panicked".into()))
                })
                .collect()
        });

        let mut shard_results = Vec::with_capacity(results.len());
        for r in results {
            shard_results.push(r?);
        }
        Ok(merge_codegen_results(abi, shard_results))
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn parse_gpu_spec_handles_modes_dedup_and_errors() {
        assert_eq!(parse_gpu_spec("", 3).unwrap(), vec![0, 1, 2]);
        assert_eq!(parse_gpu_spec("  auto ", 2).unwrap(), vec![0, 1]);
        assert_eq!(parse_gpu_spec("AUTO", 1).unwrap(), vec![0]);
        assert_eq!(parse_gpu_spec("all", 4).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(parse_gpu_spec("All", 2).unwrap(), vec![0, 1]);
        assert_eq!(parse_gpu_spec("0", 2).unwrap(), vec![0]);
        assert_eq!(parse_gpu_spec("1", 2).unwrap(), vec![1]);
        assert_eq!(parse_gpu_spec("0,1", 2).unwrap(), vec![0, 1]);
        assert_eq!(parse_gpu_spec("1, 0, 1", 3).unwrap(), vec![1, 0]);

        assert!(parse_gpu_spec("auto", 0).is_err());
        assert!(parse_gpu_spec("0", 0).is_err());
        assert!(parse_gpu_spec("2", 2).is_err());
        assert!(parse_gpu_spec("-1", 2).is_err());
        assert!(parse_gpu_spec("0,,1", 2).is_err());
        assert!(parse_gpu_spec("0,", 2).is_err());
        assert!(parse_gpu_spec(",", 2).is_err());
        assert!(parse_gpu_spec("gpu0", 2).is_err());
        assert!(parse_gpu_spec("0,foo", 2).is_err());
    }

    #[test]
    fn gpu_backend_parse_handles_aliases_and_errors() {
        assert_eq!(GpuBackend::parse("").unwrap(), GpuBackend::Auto);
        assert_eq!(GpuBackend::parse("auto").unwrap(), GpuBackend::Auto);
        assert_eq!(GpuBackend::parse("GPU").unwrap(), GpuBackend::Auto);
        assert_eq!(GpuBackend::parse("cuda").unwrap(), GpuBackend::Cuda);
        assert_eq!(GpuBackend::parse("nvidia").unwrap(), GpuBackend::Cuda);
        assert_eq!(GpuBackend::parse("hip").unwrap(), GpuBackend::Hip);
        assert_eq!(GpuBackend::parse("AMD").unwrap(), GpuBackend::Hip);
        assert_eq!(GpuBackend::parse("rocm").unwrap(), GpuBackend::Hip);
        assert!(GpuBackend::parse("metal").is_err());
    }

    #[test]
    fn is_binary_kernel_module_detects_cuda_and_hip_formats() {
        assert!(is_binary_kernel_module(Path::new("k.fatbin"), b""));
        assert!(is_binary_kernel_module(Path::new("k.cubin"), b""));
        assert!(is_binary_kernel_module(Path::new("k.hsaco"), b""));
        assert!(is_binary_kernel_module(Path::new("k.co"), b""));
        assert!(is_binary_kernel_module(Path::new("k.hipfb"), b""));
        assert!(is_binary_kernel_module(Path::new("k.bin"), &[0x50, 0xED, 0x55, 0xBA, 0]));
        assert!(is_binary_kernel_module(Path::new("k.bin"), b"\x7fELF\x02\x01"));
        assert!(is_binary_kernel_module(Path::new("k.bin"), b"__CLANG_OFFLOAD_BUNDLE__"));
        assert!(is_binary_kernel_module(Path::new("k.bin"), b"CCOB\x01\x00"));
        assert!(!is_binary_kernel_module(Path::new("k.ptx"), b".version 8.0\n"));
    }

    #[test]
    fn pinned_host_enabled_defaults_and_overrides() {
        assert!(resolve_pinned_host_enabled(ActiveGpuBackend::Hip, None));
        assert!(!resolve_pinned_host_enabled(ActiveGpuBackend::Cuda, None));
        assert!(!resolve_pinned_host_enabled(ActiveGpuBackend::Hip, Some("0")));
        assert!(!resolve_pinned_host_enabled(ActiveGpuBackend::Cuda, Some("false")));
        assert!(resolve_pinned_host_enabled(ActiveGpuBackend::Cuda, Some("1")));
        assert!(resolve_pinned_host_enabled(ActiveGpuBackend::Hip, Some("invalid")));
    }

    #[test]
    fn host_register_and_pipeline_defaults_and_overrides() {
        assert!(!resolve_host_register_enabled(ActiveGpuBackend::Cuda, None));
        assert!(!resolve_host_register_enabled(ActiveGpuBackend::Hip, None));
        assert!(resolve_host_register_enabled(ActiveGpuBackend::Cuda, Some("1")));
        assert!(resolve_host_register_enabled(ActiveGpuBackend::Hip, Some("1")));
        assert!(!resolve_host_register_enabled(ActiveGpuBackend::Cuda, Some("invalid")));

        assert!(!resolve_pipeline_enabled(ActiveGpuBackend::Cuda, None));
        assert!(!resolve_pipeline_enabled(ActiveGpuBackend::Hip, None));
        assert!(resolve_pipeline_enabled(ActiveGpuBackend::Cuda, Some("1")));
        assert!(!resolve_pipeline_enabled(ActiveGpuBackend::Cuda, Some("0")));
        assert!(!resolve_pipeline_enabled(ActiveGpuBackend::Hip, Some("false")));
    }

    #[test]
    fn e2e_chunk_bytes_defaults_and_overrides() {
        assert_eq!(resolve_e2e_chunk_bytes(ActiveGpuBackend::Hip, 10 * 1024 * 1024, None), 24 * 1024 * 1024);
        assert_eq!(resolve_e2e_chunk_bytes(ActiveGpuBackend::Cuda, 16 * 1024 * 1024, None), 0);
        assert_eq!(resolve_e2e_chunk_bytes(ActiveGpuBackend::Cuda, 24 * 1024 * 1024, None), 0);
        assert_eq!(resolve_e2e_chunk_bytes(ActiveGpuBackend::Cuda, 40 * 1024 * 1024, None), 12 * 1024 * 1024);
        assert_eq!(resolve_e2e_chunk_bytes(ActiveGpuBackend::Hip, 40 * 1024 * 1024, Some("0")), 0);
        assert_eq!(resolve_e2e_chunk_bytes(ActiveGpuBackend::Cuda, 40 * 1024 * 1024, Some("8")), 8 * 1024 * 1024);
        assert_eq!(resolve_e2e_chunk_bytes(ActiveGpuBackend::Hip, 40 * 1024 * 1024, Some("bad")), 24 * 1024 * 1024);
        assert_eq!(resolve_e2e_chunk_bytes(ActiveGpuBackend::Cuda, 40 * 1024 * 1024, Some("bad")), 12 * 1024 * 1024);
    }

    #[test]
    fn extract_fn_names_parallel_matches_serial_order() {
        let mut src = String::new();
        let mut starts = Vec::new();
        let count = 9_000usize;
        for i in 0..count {
            starts.push(src.len() as u32);
            src.push_str(&format!("fn f_{i}() {{}}\n"));
        }
        let names = extract_fn_names_parallel(src.as_bytes(), &starts).unwrap();
        assert_eq!(names.len(), count);
        assert_eq!(names[0], "f_0");
        assert_eq!(names[4500], "f_4500");
        assert_eq!(names[count - 1], format!("f_{}", count - 1));
    }

    #[test]
    fn hip_device_count_handles_missing_or_present_runtime_cleanly() {
        match GpuCompilerContext::device_count_for(GpuBackend::Hip) {
            Ok((backend, count)) => {
                assert_eq!(backend, ActiveGpuBackend::Hip);
                assert!(count >= 0);
            }
            Err(msg) => {
                assert!(
                    msg.contains("HIP") || msg.contains("hip") || msg.contains("amdhip64"),
                    "unexpected HIP error message: {msg}"
                );
            }
        }
    }

    #[test]
    fn split_source_at_fn_boundaries_preserves_bytes_and_functions() {
        let mut src = String::new();
        let total_fns = 24usize;
        for i in 0..total_fns {
            let vis = if i % 2 == 0 { "pub " } else { "" };
            src.push_str(&format!(
                "{vis}fn func_{i:02}(a: i64, b: i64) -> i64 {{\n\
                 \tlet x = a + b + {i};\n\
                 \treturn x;\n\
                 }}\n"
            ));
        }
        let bytes = src.as_bytes();

        for k in [1usize, 2, 3, 4] {
            let shards = split_source_at_fn_boundaries(bytes, k)
                .unwrap_or_else(|| panic!("expected split into {k} shards to succeed"));
            assert_eq!(shards.len(), k);

            let mut reassembled = Vec::with_capacity(bytes.len());
            let mut fn_count = 0usize;
            for (si, shard) in shards.iter().enumerate() {
                assert!(!shard.is_empty(), "shard {si} for k={k} was empty");
                assert!(
                    shard.starts_with(b"pub fn ") || shard.starts_with(b"fn "),
                    "shard {si} for k={k} started with {:?}",
                    String::from_utf8_lossy(&shard[..shard.len().min(24)])
                );
                reassembled.extend_from_slice(shard);
                let s = std::str::from_utf8(shard).unwrap();
                fn_count += s.matches("fn func_").count();
            }
            assert_eq!(reassembled, bytes, "concatenation mismatch for k={k}");
            assert_eq!(fn_count, total_fns, "fn count mismatch for k={k}");
        }

        // Not enough boundaries for 3 shards (only 2 top-level functions)
        let two_fns = b"pub fn a(x: i64) -> i64 { x }\nfn b(y: i64) -> i64 { y }\n";
        assert!(split_source_at_fn_boundaries(two_fns, 2).is_some());
        assert!(split_source_at_fn_boundaries(two_fns, 3).is_none());
        assert!(split_source_at_fn_boundaries(two_fns, 4).is_none());

        // Single/empty edge cases
        assert_eq!(split_source_at_fn_boundaries(b"", 1), Some(vec![&b""[..]]));
        assert!(split_source_at_fn_boundaries(b"", 2).is_none());
        let no_fn = b"const X: i64 = 1;\nconst Y: i64 = 2;\n";
        assert!(split_source_at_fn_boundaries(no_fn, 2).is_none());
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn gpu_find_fn_spans_matches_expected_byte_offsets() {
        let fatbin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..\\..\\cuda\\gpurustc_kernels.fatbin");
        let ctx = match GpuCompilerContext::try_new(&fatbin) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping GPU test (no CUDA device / fatbin): {e}");
                return;
            }
        };

        // Multi-block (> 2048 bytes) source with comments, strings containing braces/`fn`,
        // `pub fn`, plain `fn`, nested braces, and identifiers like `fn_helper` / `my_fn`.
        let mut src = String::from("// comment: fn fake() { }\n/* block fn fake2() { } */\n");
        let n = 64usize;
        for i in 0..n {
            let vis = if i % 2 == 0 { "pub " } else { "" };
            src.push_str(&format!(
                "{vis}fn func_{i}(a: i64, b: i64) -> i64 {{\n\
                 \tlet fn_local = a + b;\n\
                 \tlet my_fn = fn_local * 2;\n\
                 \tif my_fn > 10 {{\n\
                 \t\treturn my_fn + {i};\n\
                 \t}}\n\
                 \treturn my_fn;\n\
                 }}\n"
            ));
        }
        let bytes = src.as_bytes();
        assert!(bytes.len() > 2048, "test should span multiple 1024-byte CUDA blocks");

        let spans = ctx.find_fn_spans_gpu(bytes).expect("find_fn_spans_gpu failed");
        assert_eq!(spans.len(), n);
        for (i, &(s, e)) in spans.iter().enumerate() {
            let slice = std::str::from_utf8(&bytes[s as usize..=e as usize]).unwrap();
            assert!(
                slice.starts_with(&format!("fn func_{i}(")),
                "span {i} did not start with 'fn func_{i}(': {:?}",
                &slice[..slice.len().min(32)]
            );
            assert!(slice.ends_with('}'), "span {i} did not end with '}}'");
        }
    }

    #[cfg(windows)]
    fn jit_eval_i64(res: &CodegenResult, idx: usize, a: i64, b: i64) -> i64 {
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut u8, size: usize, fl_alloc: u32, fl_prot: u32) -> *mut u8;
            fn VirtualFree(addr: *mut u8, size: usize, fl_free: u32) -> i32;
        }
        let meta = res.metas[idx];
        assert_eq!(meta.status, 0, "codegen status != 0 for {}", res.func_names[idx]);
        unsafe {
            let mem = VirtualAlloc(core::ptr::null_mut(), res.code.len().max(4096), 0x3000, 0x40);
            assert!(!mem.is_null());
            core::ptr::copy_nonoverlapping(res.code.as_ptr(), mem, res.code.len());
            let f: extern "C" fn(i64, i64) -> i64 = core::mem::transmute(mem.add(meta.code_offset as usize));
            let v = f(a, b);
            VirtualFree(mem, 0, 0x8000);
            v
        }
    }

    #[test]
    fn gpu_e2e_compile_executes_correctly() {
        let fatbin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..\\..\\cuda\\gpurustc_kernels.fatbin");
        let ctx = match GpuCompilerContext::try_new(&fatbin) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping GPU test (no CUDA device / fatbin): {e}");
                return;
            }
        };

        let src = br#"
// Benchmark-style while loop
pub fn f_bench(a: i64, b: i64) -> i64 {
    let mut acc = a + 7;
    let mut i = 0;
    while i < 4 {
        acc += (b ^ i) + a;
        i += 1;
    }
    return acc;
}

/* if / else if / else + comparisons + unary neg */
fn f_branch(a: i64, b: i64) -> i64 {
    let mut r = 0;
    if a < b {
        r = -(a - b) * 3;
    } else if a == b {
        r = 0x10_i64 + 1_000;
    } else {
        r = (a / b) + (a % b);
    }
    r
}

fn f_bitwise(a: i64, b: i64) -> i64 {
    let mut x = (a & b) | (a ^ b);
    x <<= 2;
    x >>= 1;
    x -= 5;
    x *= 3;
    return x;
}
"#;

        let (res, lex_ms, parse_ms, cg_ms) = ctx
            .compile_source_gpu_e2e(src, TargetAbi::Win64)
            .expect("compile_source_gpu_e2e error")
            .expect("expected GPU E2E fast path to succeed");
        assert_eq!(res.func_names, vec!["f_bench", "f_branch", "f_bitwise"]);
        assert!(lex_ms >= 0.0 && parse_ms >= 0.0 && cg_ms >= 0.0);

        // f_bench(10, 5): acc = 17 + (5^0 + 10) + (5^1 + 10) + (5^2 + 10) + (5^3 + 10) = 17 + 15 + 14 + 17 + 16 = 79
        assert_eq!(jit_eval_i64(&res, 0, 10, 5), 79);
        // f_branch
        assert_eq!(jit_eval_i64(&res, 1, 3, 10), 21);
        assert_eq!(jit_eval_i64(&res, 1, 5, 5), 1016);
        assert_eq!(jit_eval_i64(&res, 1, 17, 5), 5);
        // f_bitwise(12, 5): (12&5)|(12^5)=13, <<2=52, >>1=26, -5=21, *3=63
        assert_eq!(jit_eval_i64(&res, 2, 12, 5), 63);
    }

    #[test]
    fn gpu_e2e_compile_falls_back_on_unsupported() {
        let fatbin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..\\..\\cuda\\gpurustc_kernels.fatbin");
        let ctx = match GpuCompilerContext::try_new(&fatbin) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping GPU test (no CUDA device / fatbin): {e}");
                return;
            }
        };

        // Function call -> must return Ok(None) for CPU fallback
        let src_call = b"fn helper(x: i64) -> i64 { x + 1 }\nfn main_fn(a: i64) -> i64 { helper(a) }\n";
        let res = ctx
            .compile_source_gpu_e2e(src_call, TargetAbi::Win64)
            .expect("compile_source_gpu_e2e error");
        assert!(res.is_none(), "expected Ok(None) fallback on function call");

        // `for` loop -> must return Ok(None) for CPU fallback
        let src_for = b"fn f_for(n: i64) -> i64 { let mut s = 0; for i in 0..n { s += i; } s }\n";
        let res = ctx
            .compile_source_gpu_e2e(src_for, TargetAbi::Win64)
            .expect("compile_source_gpu_e2e error");
        assert!(res.is_none(), "expected Ok(None) fallback on for loop");
    }

    #[test]
    fn gpu_e2e_mir_optimizer_folds_constants_identities_dce_and_preserves_loops() {
        let fatbin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..\\..\\cuda\\gpurustc_kernels.fatbin");
        let ctx = match GpuCompilerContext::try_new(&fatbin) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping GPU test (no CUDA device / fatbin): {e}");
                return;
            }
        };
        assert!(
            ctx.k_optimize_mir_gpu.is_some(),
            "k_optimize_mir_gpu should be present in rebuilt fatbin"
        );

        let src = br#"
pub fn f_fold_and_dce(a: i64, b: i64) -> i64 {
    let c = (2 + 3) * 4 - (10 / 2) + (17 % 5);
    let x = (a + 0) * 1;
    let y = (x ^ 0) | 0;
    let z = y & -1;
    let zero1 = b * 0;
    let zero2 = b & 0;
    let dead1 = a * 7 + b * 13;
    let dead2 = dead1 ^ 999;
    return z + c + zero1 + zero2;
}

pub fn f_loop_carried(a: i64, b: i64) -> i64 {
    let mut sum = 0;
    let mut i = 0;
    while i < b {
        let tmp = sum + a;
        sum = tmp + i;
        i += 1;
    }
    return sum;
}
"#;

        let (res, _, _, _) = ctx
            .compile_source_gpu_e2e(src, TargetAbi::Win64)
            .expect("compile_source_gpu_e2e error")
            .expect("expected GPU E2E fast path to succeed");

        assert_eq!(res.func_names, vec!["f_fold_and_dce", "f_loop_carried"]);
        // c = 20 - 5 + 2 = 17; result = a + 17
        assert_eq!(jit_eval_i64(&res, 0, 100, 999), 117);
        assert_eq!(jit_eval_i64(&res, 0, -17, 42), 0);
        // After constant folding + identities + DCE, f_fold_and_dce should be tiny (< 64 bytes of x86-64!)
        assert!(
            res.metas[0].code_len < 64,
            "expected optimized f_fold_and_dce code_len < 64, got {}",
            res.metas[0].code_len
        );

        // f_loop_carried(10, 5) = 5*10 + (0+1+2+3+4) = 60
        assert_eq!(jit_eval_i64(&res, 1, 10, 5), 60);
        assert_eq!(jit_eval_i64(&res, 1, 7, 0), 0);
        assert_eq!(jit_eval_i64(&res, 1, 3, 4), 18);
    }

    #[test]
    fn gpu_ordered_spans_multiblock_e2e_preserves_order_and_executes() {
        let fatbin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..\\..\\cuda\\gpurustc_kernels.fatbin");
        let ctx = match GpuCompilerContext::try_new(&fatbin) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping GPU test (no CUDA device / fatbin): {e}");
                return;
            }
        };
        assert!(ctx.k_fn_span_count_blocks.is_some(), "k_fn_span_count_blocks missing");
        assert!(ctx.k_u32_scan_blocks.is_some(), "k_u32_scan_blocks missing");
        assert!(ctx.k_find_fn_spans_ordered.is_some(), "k_find_fn_spans_ordered missing");
        assert!(ctx.k_compact_code_block_sums.is_some(), "k_compact_code_block_sums missing");
        assert!(ctx.k_compact_code_scan_blocks.is_some(), "k_compact_code_scan_blocks missing");
        assert!(ctx.k_compact_code_copy.is_some(), "k_compact_code_copy missing");

        // Build a multi-block source (> 16 KB) with an empty comment-only block in the middle
        // to exercise both multi-block prefix sums and the zero-count block quick-exit path.
        let mut src = String::new();
        let total_fns = 200usize;
        for i in 0..total_fns {
            if i == 100 {
                // > 2048 bytes of pure comment padding (guarantees >= 1 empty 1024-byte block)
                for _ in 0..40 {
                    src.push_str("// padding comment block with fake fn ignored() { }\n");
                }
            }
            src.push_str(&format!(
                "pub fn f_{i:04}(a: i64, b: i64) -> i64 {{\n\
                 \tlet mut x = a + {i};\n\
                 \tx += b * 2;\n\
                 \treturn x;\n\
                 }}\n"
            ));
        }
        assert!(src.len() > 16384);

        let (res, _, _, _) = ctx
            .compile_source_gpu_e2e(src.as_bytes(), TargetAbi::Win64)
            .expect("compile_source_gpu_e2e error")
            .expect("expected GPU E2E fast path to succeed");

        assert_eq!(res.func_names.len(), total_fns);
        for i in 0..total_fns {
            assert_eq!(res.func_names[i], format!("f_{i:04}"));
        }
        // Verify 16-byte-aligned tight compaction eliminated stride padding waste
        let mut expected_off = 0u32;
        for m in &res.metas {
            assert_eq!(m.code_offset, expected_off, "expected tight 16-byte aligned offset");
            assert_eq!(m.code_offset % 16, 0);
            expected_off += (m.code_len + 15) & !15;
        }
        assert_eq!(res.code.len(), expected_off as usize);
        // Uncompacted would be 200 * 1664 = 332,800 bytes; compacted should be < 20,000 bytes!
        assert!(
            res.code.len() < 32_768,
            "expected compacted code < 32 KB, got {} bytes",
            res.code.len()
        );

        // Spot-check first, middle (before & after padding), and last functions via JIT
        for &idx in &[0usize, 1, 99, 100, 101, 199] {
            assert_eq!(jit_eval_i64(&res, idx, 10, 7), 10 + (idx as i64) + 14);
        }
    }

    #[test]
    fn gpu_e2e_compaction_multiblock_600_funcs_executes_correctly() {
        let fatbin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..\\..\\cuda\\gpurustc_kernels.fatbin");
        let ctx = match GpuCompilerContext::try_new(&fatbin) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping GPU test (no CUDA device / fatbin): {e}");
                return;
            }
        };
        assert!(ctx.k_compact_code_block_sums.is_some());
        assert!(ctx.k_compact_code_scan_blocks.is_some());
        assert!(ctx.k_compact_code_copy.is_some());

        // 600 functions (> 2 compaction blocks of 256) with varying body sizes to exercise
        // multi-block compaction prefix sum across block boundaries (255 -> 256, 511 -> 512).
        let mut src = String::new();
        let total_fns = 600usize;
        for i in 0..total_fns {
            if i % 3 == 0 {
                src.push_str(&format!(
                    "pub fn g_{i:04}(a: i64, b: i64) -> i64 {{ return a + b + {i}; }}\n"
                ));
            } else {
                src.push_str(&format!(
                    "pub fn g_{i:04}(a: i64, b: i64) -> i64 {{\n\
                     \tlet mut x = a * 3 + {i};\n\
                     \tif b > 0 {{ x += b; }} else {{ x -= b; }}\n\
                     \treturn x;\n\
                     }}\n"
                ));
            }
        }

        let (res, _, _, _) = ctx
            .compile_source_gpu_e2e(src.as_bytes(), TargetAbi::Win64)
            .expect("compile_source_gpu_e2e error")
            .expect("expected GPU E2E fast path to succeed");

        assert_eq!(res.func_names.len(), total_fns);
        let mut expected_off = 0u32;
        for m in &res.metas {
            assert_eq!(m.code_offset, expected_off);
            expected_off += (m.code_len + 15) & !15;
        }
        assert_eq!(res.code.len(), expected_off as usize);

        // Spot-check across all 3 compaction blocks (0..255, 256..511, 512..599)
        for &idx in &[0usize, 1, 254, 255, 256, 257, 511, 512, 599] {
            let expected = if idx % 3 == 0 {
                10 + 7 + idx as i64
            } else {
                10 * 3 + idx as i64 + 7
            };
            assert_eq!(jit_eval_i64(&res, idx, 10, 7), expected, "mismatch at fn {idx}");
        }
    }

    #[test]
    fn merge_codegen_results_pads_x86_with_int3_and_mcu_with_zero() {
        let mk_shard = |abi: TargetAbi, name: &str, bytes: &[u8]| CodegenResult {
            abi,
            func_names: vec![name.to_string()],
            metas: vec![CodegenFuncMeta {
                code_offset: 0,
                code_len: bytes.len() as u32,
                status: 0,
                reserved: 0,
            }],
            code: bytes.to_vec(),
        };

        let x86 = merge_codegen_results(
            TargetAbi::Win64,
            vec![
                mk_shard(TargetAbi::Win64, "a", &[0xC3]),
                mk_shard(TargetAbi::Win64, "b", &[0x90, 0xC3]),
            ],
        );
        assert_eq!(x86.metas[0].code_offset, 0);
        assert_eq!(x86.metas[1].code_offset, 16);
        assert!(x86.code[1..16].iter().all(|&b| b == 0xCC));
        assert_eq!(&x86.code[16..18], &[0x90, 0xC3]);

        let mcu = merge_codegen_results(
            TargetAbi::Riscv32Imac,
            vec![
                mk_shard(TargetAbi::Riscv32Imac, "a", &[0x82, 0x80]),
                mk_shard(TargetAbi::Riscv32Imac, "b", &[0x01, 0x00]),
            ],
        );
        assert_eq!(mcu.metas[0].code_offset, 0);
        assert_eq!(mcu.metas[1].code_offset, 16);
        assert!(mcu.code[2..16].iter().all(|&b| b == 0x00));
        assert_eq!(&mcu.code[16..18], &[0x01, 0x00]);
    }
}
