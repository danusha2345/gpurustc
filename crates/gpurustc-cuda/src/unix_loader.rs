#![cfg(unix)]
//! Zero-dependency POSIX `dlopen` / `dlsym` / `dlclose` loader for the CUDA Driver API
//! (`libcuda.so.1`) on Linux / Unix hosts.

use core::ffi::{CStr, c_char, c_int, c_void};

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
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
            let handle = unsafe { dlopen(cand.as_ptr() as *const c_char, RTLD_NOW | RTLD_LOCAL) };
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

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = dlclose(self.0);
            }
            self.0 = core::ptr::null_mut();
        }
    }
}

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
}
