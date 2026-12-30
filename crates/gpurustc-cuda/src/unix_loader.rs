#![cfg(unix)]
//! Zero-dependency POSIX `dlopen` / `dlsym` loader for the CUDA Driver API
//! (`libcuda.so.1`) and AMD HIP runtime (`libamdhip64.so`) on Linux / Unix hosts.

use core::ffi::{CStr, c_char, c_int, c_void};
use std::ffi::CString;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
#[cfg(target_os = "linux")]
const RTLD_NODELETE: c_int = 0x1000;
#[cfg(not(target_os = "linux"))]
const RTLD_NODELETE: c_int = 0;

#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

fn last_dlerror() -> String {
    unsafe {
        let err = dlerror();
        if err.is_null() {
            "unknown dlerror".to_string()
        } else {
            CStr::from_ptr(err).to_string_lossy().into_owned()
        }
    }
}

/// Owned dynamic shared library handle loaded via POSIX `dlopen`.
pub(crate) struct DynLib(*mut c_void);

impl DynLib {
    /// Dynamically open the system NVIDIA CUDA driver shared library.
    ///
    /// Tries standard sonames (`libcuda.so.1`, `libcuda.so`) first, then common
    /// Linux x86_64 multiarch library paths as fallbacks.
    pub(crate) fn open_cuda() -> Result<Self, String> {
        const CANDIDATES: &[&[u8]] = &[
            b"libcuda.so.1\0",
            b"libcuda.so\0",
            b"/usr/lib/x86_64-linux-gnu/libcuda.so.1\0",
            b"/usr/lib64/libcuda.so.1\0",
        ];

        let mut last_err = String::new();
        for &cand in CANDIDATES {
            let handle = unsafe {
                dlopen(
                    cand.as_ptr() as *const c_char,
                    RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE,
                )
            };
            if !handle.is_null() {
                return Ok(Self(handle));
            }
            last_err = last_dlerror();
        }

        Err(format!(
            "failed to load CUDA driver (tried libcuda.so.1, libcuda.so, \
             /usr/lib/x86_64-linux-gnu/libcuda.so.1, /usr/lib64/libcuda.so.1): {last_err}"
        ))
    }

    /// Dynamically open the system AMD HIP runtime shared library (`libamdhip64.so`).
    ///
    /// Honors `ROCM_PATH` and `HIP_PATH` if set, then tries standard sonames and
    /// `/opt/rocm` install paths.
    pub(crate) fn open_hip() -> Result<Self, String> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(rocm) = std::env::var("ROCM_PATH") {
            let base = rocm.trim_end_matches('/');
            if !base.is_empty() {
                candidates.push(format!("{base}/lib/libamdhip64.so"));
                candidates.push(format!("{base}/lib/libamdhip64.so.7"));
                candidates.push(format!("{base}/lib/libamdhip64.so.6"));
            }
        }
        if let Ok(hip) = std::env::var("HIP_PATH") {
            let base = hip.trim_end_matches('/');
            if !base.is_empty() {
                candidates.push(format!("{base}/lib/libamdhip64.so"));
                candidates.push(format!("{base}/lib/libamdhip64.so.7"));
            }
        }
        for fixed in [
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "libamdhip64.so.5",
            "/opt/rocm/lib/libamdhip64.so",
            "/opt/rocm/lib/libamdhip64.so.7",
            "/opt/rocm/lib/libamdhip64.so.6",
            "/opt/rocm/hip/lib/libamdhip64.so",
        ] {
            candidates.push(fixed.to_string());
        }

        let mut last_err = String::new();
        for cand in &candidates {
            if let Ok(cname) = CString::new(cand.as_str()) {
                let handle = unsafe {
                    dlopen(cname.as_ptr(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE)
                };
                if !handle.is_null() {
                    return Ok(Self(handle));
                }
                last_err = last_dlerror();
            }
        }

        Err(format!(
            "failed to load AMD HIP runtime (tried {}): {last_err}",
            candidates.join(", ")
        ))
    }

    /// Resolve a NUL-terminated symbol name from this shared library.
    ///
    /// # Safety
    /// The caller must transmute the returned pointer to the exact C ABI function
    /// signature of the requested symbol, and must ensure `self` outlives any use
    /// of the resolved pointer.
    pub(crate) unsafe fn symbol(&self, name: &[u8]) -> Result<*const c_void, String> {
        if name.last() != Some(&0) {
            return Err("symbol name must be NUL-terminated".to_string());
        }
        let label = core::str::from_utf8(&name[..name.len() - 1]).unwrap_or("<non-utf8>");
        // Clear any stale dlerror before calling dlsym.
        unsafe {
            let _ = dlerror();
        }
        let ptr = unsafe { dlsym(self.0, name.as_ptr() as *const c_char) };
        if ptr.is_null() {
            return Err(format!("missing CUDA symbol {label}: {}", last_dlerror()));
        }
        Ok(ptr as *const c_void)
    }
}

// Intentionally do NOT implement `Drop` / call `dlclose()` for `DynLib`.
// GPU driver runtimes (`libcuda.so.1`, `libamdhip64.so`, `libhsa-runtime64.so`)
// register process-global state, background threads, and `atexit`/TLS destructors
// that segfault if unmapped via `dlclose()` before process exit (notably observed
// on ROCm 7.2.4 + WSL2). Keeping handles resident via `RTLD_NODELETE` matches our
// Windows `LoadLibraryA` behavior (no `FreeLibrary`).

#[cfg(test)]
mod tests {
    use super::DynLib;

    #[test]
    fn open_cuda_handles_missing_or_present_driver_cleanly() {
        match DynLib::open_cuda() {
            Ok(lib) => {
                // On hosts with an NVIDIA driver installed, cuInit must resolve
                // and a non-NUL-terminated name must be rejected cleanly.
                let cu_init = unsafe { lib.symbol(b"cuInit\0") };
                assert!(cu_init.is_ok(), "expected cuInit in libcuda: {cu_init:?}");
                let bad = unsafe { lib.symbol(b"cuInit") };
                assert!(bad.is_err(), "expected error for missing NUL terminator");
            }
            Err(msg) => {
                assert!(
                    msg.contains("libcuda.so.1"),
                    "unexpected error message: {msg}"
                );
            }
        }
    }

    #[test]
    fn open_hip_handles_missing_or_present_driver_cleanly() {
        match DynLib::open_hip() {
            Ok(lib) => {
                let hip_init = unsafe { lib.symbol(b"hipInit\0") };
                assert!(hip_init.is_ok(), "expected hipInit in libamdhip64: {hip_init:?}");
                let bad = unsafe { lib.symbol(b"hipInit") };
                assert!(bad.is_err(), "expected error for missing NUL terminator");
            }
            Err(msg) => {
                assert!(
                    msg.contains("libamdhip64.so"),
                    "unexpected error message: {msg}"
                );
            }
        }
    }
}
