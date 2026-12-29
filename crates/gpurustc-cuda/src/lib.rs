//! Zero-dependency dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) runner
//! for `gpurustc_kernels.fatbin` / `gpurustc_kernels.ptx`. Works identically on Native NVIDIA and GCL6 drivers.

#[cfg(unix)]
mod unix_loader;

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::path::Path;
use gpurustc_ir::{CodegenFuncMeta, CodegenResult, MirFuncHeader, MirInst, MirModule, TargetAbi};

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;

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
    cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    cu_module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void
    ) -> CuResult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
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
    Ok(CudaApi {
        cu_init: sym!("cuInit"),
        cu_device_get_count: sym!("cuDeviceGetCount"),
        cu_device_get: sym!("cuDeviceGet"),
        cu_device_get_name: sym!("cuDeviceGetName"),
        cu_ctx_create: sym!("cuCtxCreate_v2"),
        cu_ctx_destroy: sym!("cuCtxDestroy_v2"),
        cu_module_load_data: sym!("cuModuleLoadData"),
        cu_module_unload: sym!("cuModuleUnload"),
        cu_module_get_function: sym!("cuModuleGetFunction"),
        cu_mem_alloc: sym!("cuMemAlloc_v2"),
        cu_mem_free: sym!("cuMemFree_v2"),
        cu_memcpy_htod: sym!("cuMemcpyHtoD_v2"),
        cu_memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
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
    Ok(CudaApi {
        cu_init: sym!("cuInit"),
        cu_device_get_count: sym!("cuDeviceGetCount"),
        cu_device_get: sym!("cuDeviceGet"),
        cu_device_get_name: sym!("cuDeviceGetName"),
        cu_ctx_create: sym!("cuCtxCreate_v2"),
        cu_ctx_destroy: sym!("cuCtxDestroy_v2"),
        cu_module_load_data: sym!("cuModuleLoadData"),
        cu_module_unload: sym!("cuModuleUnload"),
        cu_module_get_function: sym!("cuModuleGetFunction"),
        cu_mem_alloc: sym!("cuMemAlloc_v2"),
        cu_mem_free: sym!("cuMemFree_v2"),
        cu_memcpy_htod: sym!("cuMemcpyHtoD_v2"),
        cu_memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
        cu_launch_kernel: sym!("cuLaunchKernel"),
        cu_ctx_synchronize: sym!("cuCtxSynchronize"),
        _lib: lib,
    })
}

#[cfg(not(any(windows, unix)))]
unsafe fn load_cuda_api() -> Result<CudaApi, String> {
    Err("CUDA Driver API dynamic loading is supported on Windows and Unix".into())
}

pub struct GpuCompilerContext {
    api: CudaApi,
    ctx: CuContext,
    module: CuModule,
    k_dfa_block_scan: CuFunction,
    k_dfa_scan_blocks: CuFunction,
    k_dfa_apply_prefix: CuFunction,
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
    pub device_name: String,
}

impl GpuCompilerContext {
    /// Initialize CUDA device 0 and load a `.fatbin` (precompiled SASS + PTX fallback)
    /// or `.ptx` kernel module.
    pub fn try_new(kernel_path: &Path) -> Result<Self, String> {
        let mut kernel_bytes = std::fs::read(kernel_path)
            .map_err(|e| format!("failed to read kernel module {}: {e}", kernel_path.display()))?;
        let is_binary_module = kernel_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("fatbin") || e.eq_ignore_ascii_case("cubin"))
            .unwrap_or(false)
            || kernel_bytes.starts_with(&[0x50, 0xED, 0x55, 0xBA]) // CUDA fatbin magic (0xBA55ED50 LE)
            || kernel_bytes.starts_with(&[0x7F, b'E', b'L', b'F']); // ELF cubin
        if !is_binary_module {
            // Text PTX must be NUL-terminated for cuModuleLoadData.
            kernel_bytes.push(0);
        }

        unsafe {
            let api = load_cuda_api()?;
            let rc = (api.cu_init)(0);
            if rc != 0 { return Err(format!("cuInit failed (rc={rc})")); }
            let mut count = 0;
            let rc = (api.cu_device_get_count)(&mut count);
            if rc != 0 || count <= 0 { return Err(format!("no CUDA GPU available (rc={rc}, count={count})")); }
            let mut dev = 0;
            if (api.cu_device_get)(&mut dev, 0) != 0 { return Err("cuDeviceGet(0) failed".into()); }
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

            let get_fn = |name: &str| -> Result<CuFunction, String> {
                let c = CString::new(name).unwrap();
                let mut f = core::ptr::null_mut();
                let r = (api.cu_module_get_function)(&mut f, module, c.as_ptr());
                if r != 0 { Err(format!("cuModuleGetFunction({name}) failed (rc={r})")) } else { Ok(f) }
            };

            let k_mir_x86 = get_fn("k_mir_to_x86_64")?;
            let k_mir_x86_small = get_fn("k_mir_to_x86_64_small").unwrap_or(k_mir_x86);

            Ok(Self {
                k_dfa_block_scan: get_fn("k_dfa_block_scan")?,
                k_dfa_scan_blocks: get_fn("k_dfa_scan_blocks")?,
                k_dfa_apply_prefix: get_fn("k_dfa_apply_prefix")?,
                k_token_stats: get_fn("k_token_stats_gpu")?,
                k_brace_block_scan: get_fn("k_brace_block_scan").ok(),
                k_brace_scan_blocks: get_fn("k_brace_scan_blocks").ok(),
                k_fn_span_count_blocks: get_fn("k_fn_span_count_blocks").ok(),
                k_u32_scan_blocks: get_fn("k_u32_scan_blocks").ok(),
                k_find_fn_spans_ordered: get_fn("k_find_fn_spans_ordered").ok(),
                k_find_fn_spans: get_fn("k_find_fn_spans").ok(),
                k_parse_fns_gpu: get_fn("k_parse_fns_gpu").ok(),
                k_optimize_mir_gpu: get_fn("k_optimize_mir_gpu").ok(),
                k_compact_code_block_sums: get_fn("k_compact_code_block_sums").ok(),
                k_compact_code_scan_blocks: get_fn("k_compact_code_scan_blocks").ok(),
                k_compact_code_copy: get_fn("k_compact_code_copy").ok(),
                k_mir_x86,
                k_mir_x86_small,
                api, ctx, module, device_name,
            })
        }
    }

    /// Run the 3-pass block-level shared-memory 9-state DFA monoid lexer on CUDA cores.
    pub fn dfa_lex_gpu(&self, src: &[u8]) -> Result<Vec<u8>, String> {
        let n = src.len();
        if n == 0 { return Ok(Vec::new()); }
        let n_u32 = n as u32;
        let num_blocks = (n_u32 + 1023) / 1024;

        // Single contiguous device buffer: [src | states | block_totals] (16-byte aligned)
        let off_st = (n + 15) & !15;
        let off_totals = (off_st + n + 15) & !15;
        let totals_bytes = (num_blocks as usize) * 9;
        let total_bytes = off_totals + totals_bytes;

        unsafe {
            let mut d_buf: CuDevicePtr = 0;
            let rc = (self.api.cu_mem_alloc)(&mut d_buf, total_bytes);
            if rc != 0 { return Err(format!("cuMemAlloc({total_bytes}) failed rc={rc}")); }

            let mut d_src = d_buf;
            let mut d_st = d_buf + off_st as u64;
            let mut d_totals = d_buf + off_totals as u64;

            let res = (|| -> Result<Vec<u8>, String> {
                let rc = (self.api.cu_memcpy_htod)(d_src, src.as_ptr() as *const c_void, n);
                if rc != 0 { return Err(format!("cuMemcpyHtoD(src) failed rc={rc}")); }

                // Pass 1: Block-level shared-memory reduction (1024 bytes/block, 256 threads)
                let mut n_arg = n_u32;
                let mut p_pass1: [*mut c_void; 3] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut n_arg as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_block_scan, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass1.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 { return Err(format!("k_dfa_block_scan failed rc={rc}")); }

                // Pass 2: Single-block inclusive scan over block_totals
                if num_blocks > 1 {
                    let mut nb_arg = num_blocks;
                    let mut p_pass2: [*mut c_void; 2] = [
                        &mut d_totals as *mut _ as *mut c_void,
                        &mut nb_arg as *mut _ as *mut c_void,
                    ];
                    let rc = (self.api.cu_launch_kernel)(
                        self.k_dfa_scan_blocks, 1, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass2.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 { return Err(format!("k_dfa_scan_blocks failed rc={rc}")); }
                }

                // Pass 3: Apply block prefix and emit final uint8_t states
                let mut n_arg3 = n_u32;
                let mut p_pass3: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut n_arg3 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_apply_prefix, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass3.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 { return Err(format!("k_dfa_apply_prefix failed rc={rc}")); }

                let rc = (self.api.cu_ctx_synchronize)();
                if rc != 0 { return Err(format!("cuCtxSynchronize failed rc={rc}")); }

                let mut out = vec![0u8; n];
                let rc = (self.api.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, d_st, n);
                if rc != 0 { return Err(format!("cuMemcpyDtoH(states) failed rc={rc}")); }
                Ok(out)
            })();

            let _ = (self.api.cu_mem_free)(d_buf);
            res
        }
    }

    /// Internal helper: runs 3-pass DFA lexing + `k_token_stats_gpu` in a single VRAM allocation
    /// (zero extra H2D). Optionally skips D2H of the `states` buffer when only stats are needed.
    fn run_dfa_and_stats_gpu(
        &self,
        src: &[u8],
        copy_states_dtoh: bool,
    ) -> Result<(Vec<u8>, [u64; 4]), String> {
        let n = src.len();
        if n == 0 {
            return Ok((Vec::new(), [0u64; 4]));
        }
        let n_u32 = n as u32;
        let num_blocks = (n_u32 + 1023) / 1024;

        // Single contiguous device buffer: [src | states | block_totals | stats_out] (16-byte aligned)
        let off_st = (n + 15) & !15;
        let off_totals = (off_st + n + 15) & !15;
        let totals_bytes = (num_blocks as usize) * 9;
        let off_stats = (off_totals + totals_bytes + 15) & !15;
        let stats_bytes = 4 * core::mem::size_of::<u64>();
        let total_bytes = off_stats + stats_bytes;

        unsafe {
            let mut d_buf: CuDevicePtr = 0;
            let rc = (self.api.cu_mem_alloc)(&mut d_buf, total_bytes);
            if rc != 0 { return Err(format!("cuMemAlloc({total_bytes}) failed rc={rc}")); }

            let mut d_src = d_buf;
            let mut d_st = d_buf + off_st as u64;
            let mut d_totals = d_buf + off_totals as u64;
            let mut d_stats = d_buf + off_stats as u64;

            let res = (|| -> Result<(Vec<u8>, [u64; 4]), String> {
                let rc = (self.api.cu_memcpy_htod)(d_src, src.as_ptr() as *const c_void, n);
                if rc != 0 { return Err(format!("cuMemcpyHtoD(src) failed rc={rc}")); }

                let zero_stats = [0u64; 4];
                let rc = (self.api.cu_memcpy_htod)(
                    d_stats,
                    zero_stats.as_ptr() as *const c_void,
                    stats_bytes,
                );
                if rc != 0 { return Err(format!("cuMemcpyHtoD(stats_zero) failed rc={rc}")); }

                // Pass 1: Block-level shared-memory reduction (1024 bytes/block, 256 threads)
                let mut n_arg = n_u32;
                let mut p_pass1: [*mut c_void; 3] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut n_arg as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_block_scan, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass1.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 { return Err(format!("k_dfa_block_scan failed rc={rc}")); }

                // Pass 2: Single-block inclusive scan over block_totals
                if num_blocks > 1 {
                    let mut nb_arg = num_blocks;
                    let mut p_pass2: [*mut c_void; 2] = [
                        &mut d_totals as *mut _ as *mut c_void,
                        &mut nb_arg as *mut _ as *mut c_void,
                    ];
                    let rc = (self.api.cu_launch_kernel)(
                        self.k_dfa_scan_blocks, 1, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass2.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 { return Err(format!("k_dfa_scan_blocks failed rc={rc}")); }
                }

                // Pass 3: Apply block prefix and emit final uint8_t states
                let mut n_arg3 = n_u32;
                let mut p_pass3: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut n_arg3 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_apply_prefix, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass3.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 { return Err(format!("k_dfa_apply_prefix failed rc={rc}")); }

                // Pass 4: Parallel GPU token & keyword scanner directly on (d_src, d_st) in VRAM
                let mut n_arg4 = n_u32;
                let mut p_pass4: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut n_arg4 as *mut _ as *mut c_void,
                    &mut d_stats as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_token_stats, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass4.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 { return Err(format!("k_token_stats_gpu failed rc={rc}")); }

                let rc = (self.api.cu_ctx_synchronize)();
                if rc != 0 { return Err(format!("cuCtxSynchronize failed rc={rc}")); }

                let mut stats = [0u64; 4];
                let rc = (self.api.cu_memcpy_dtoh)(
                    stats.as_mut_ptr() as *mut c_void,
                    d_stats,
                    stats_bytes,
                );
                if rc != 0 { return Err(format!("cuMemcpyDtoH(stats) failed rc={rc}")); }

                let states = if copy_states_dtoh {
                    let mut out = vec![0u8; n];
                    let rc = (self.api.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, d_st, n);
                    if rc != 0 { return Err(format!("cuMemcpyDtoH(states) failed rc={rc}")); }
                    out
                } else {
                    Vec::new()
                };

                Ok((states, stats))
            })();

            let _ = (self.api.cu_mem_free)(d_buf);
            res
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
            let mut d_buf: CuDevicePtr = 0;
            let rc = (self.api.cu_mem_alloc)(&mut d_buf, total_bytes);
            if rc != 0 {
                return Err(format!("cuMemAlloc({total_bytes}) failed rc={rc}"));
            }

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
                let rc = (self.api.cu_memcpy_htod)(d_src, src.as_ptr() as *const c_void, n);
                if rc != 0 {
                    return Err(format!("cuMemcpyHtoD(src) failed rc={rc}"));
                }
                if ordered_kernels.is_none() {
                    let zero_counts = [0u32; 2];
                    let rc = (self.api.cu_memcpy_htod)(
                        d_counts,
                        zero_counts.as_ptr() as *const c_void,
                        counts_bytes,
                    );
                    if rc != 0 {
                        return Err(format!("cuMemcpyHtoD(counts_zero) failed rc={rc}"));
                    }
                }

                // Pass 1: DFA block scan
                let mut n_arg1 = n_u32;
                let mut p_pass1: [*mut c_void; 3] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut n_arg1 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_block_scan, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass1.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_block_scan failed rc={rc}"));
                }

                // Pass 2: DFA block prefix scan
                if num_blocks > 1 {
                    let mut nb_arg = num_blocks;
                    let mut p_pass2: [*mut c_void; 2] = [
                        &mut d_totals as *mut _ as *mut c_void,
                        &mut nb_arg as *mut _ as *mut c_void,
                    ];
                    let rc = (self.api.cu_launch_kernel)(
                        self.k_dfa_scan_blocks, 1, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass2.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_dfa_scan_blocks failed rc={rc}"));
                    }
                }

                // Pass 3: DFA apply prefix -> d_st
                let mut n_arg3 = n_u32;
                let mut p_pass3: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut n_arg3 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_apply_prefix, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass3.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_apply_prefix failed rc={rc}"));
                }

                // Pass 4: Brace block net delta scan
                let mut n_arg4 = n_u32;
                let mut p_pass4: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut d_bdeltas as *mut _ as *mut c_void,
                    &mut n_arg4 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    k_brace_block_scan, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass4.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_brace_block_scan failed rc={rc}"));
                }

                // Pass 5: Brace block prefix sum
                if num_blocks > 1 {
                    let mut nb_arg5 = num_blocks;
                    let mut p_pass5: [*mut c_void; 2] = [
                        &mut d_bdeltas as *mut _ as *mut c_void,
                        &mut nb_arg5 as *mut _ as *mut c_void,
                    ];
                    let rc = (self.api.cu_launch_kernel)(
                        k_brace_scan_blocks, 1, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass5.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_brace_scan_blocks failed rc={rc}"));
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
                    let rc = (self.api.cu_launch_kernel)(
                        k_count_blocks, num_blocks, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass6a.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_fn_span_count_blocks failed rc={rc}"));
                    }

                    let mut nb_arg6b = num_blocks;
                    let mut p_pass6b: [*mut c_void; 4] = [
                        &mut d_blk_starts as *mut _ as *mut c_void,
                        &mut d_blk_ends as *mut _ as *mut c_void,
                        &mut nb_arg6b as *mut _ as *mut c_void,
                        &mut d_counts as *mut _ as *mut c_void,
                    ];
                    let rc = (self.api.cu_launch_kernel)(
                        k_u32_scan, 1, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass6b.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_u32_scan_blocks failed rc={rc}"));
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
                    let rc = (self.api.cu_launch_kernel)(
                        k_find_ordered, num_blocks, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass6c.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_find_fn_spans_ordered failed rc={rc}"));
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
                    let rc = (self.api.cu_launch_kernel)(
                        k_find_fn_spans_legacy.unwrap(), num_blocks, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass6.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_find_fn_spans failed rc={rc}"));
                    }
                }

                let rc = (self.api.cu_ctx_synchronize)();
                if rc != 0 {
                    return Err(format!("cuCtxSynchronize failed rc={rc}"));
                }

                let mut counts = [0u32; 2];
                let rc = (self.api.cu_memcpy_dtoh)(
                    counts.as_mut_ptr() as *mut c_void,
                    d_counts,
                    counts_bytes,
                );
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoH(counts) failed rc={rc}"));
                }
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
                let rc = (self.api.cu_memcpy_dtoh)(
                    starts.as_mut_ptr() as *mut c_void,
                    d_starts,
                    (start_count as usize) * core::mem::size_of::<u32>(),
                );
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoH(fn_starts) failed rc={rc}"));
                }
                if end_count > 0 {
                    let rc = (self.api.cu_memcpy_dtoh)(
                        ends.as_mut_ptr() as *mut c_void,
                        d_ends,
                        (end_count as usize) * core::mem::size_of::<u32>(),
                    );
                    if rc != 0 {
                        return Err(format!("cuMemcpyDtoH(fn_ends) failed rc={rc}"));
                    }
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

            let _ = (self.api.cu_mem_free)(d_buf);
            res
        }
    }

    /// Compile all functions in a `MirModule` in parallel on CUDA cores (1 thread per function).
    pub fn codegen_module_gpu(&self, module: &MirModule, abi: TargetAbi) -> Result<CodegenResult, String> {
        let nf = module.funcs.len();
        if nf == 0 {
            return Ok(CodegenResult { abi, func_names: Vec::new(), metas: Vec::new(), code: Vec::new() });
        }
        let max_insts = module.funcs.iter().map(|f| f.inst_count).max().unwrap_or(1) as usize;
        let max_reg_count = module.funcs.iter().map(|f| f.reg_count).max().unwrap_or(0);
        let stride = ((max_insts * 36 + 128 + 15) & !15) as u32;
        let use_small_kernel = max_reg_count <= 64 && stride <= u16::MAX as u32;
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
            let mut d_buf: CuDevicePtr = 0;
            let rc = (self.api.cu_mem_alloc)(&mut d_buf, total_bytes);
            if rc != 0 { return Err(format!("cuMemAlloc({total_bytes}) failed rc={rc}")); }

            let mut d_funcs = d_buf;
            let mut d_insts = d_buf + off_insts as u64;
            let mut d_code = d_buf + off_code as u64;
            let mut d_meta = d_buf + off_meta as u64;

            let res = (|| -> Result<CodegenResult, String> {
                let rc = (self.api.cu_memcpy_htod)(d_funcs, module.funcs.as_ptr() as *const c_void, funcs_bytes);
                if rc != 0 { return Err(format!("cuMemcpyHtoD(funcs) failed rc={rc}")); }
                if !module.insts.is_empty() {
                    let rc = (self.api.cu_memcpy_htod)(d_insts, module.insts.as_ptr() as *const c_void, insts_bytes);
                    if rc != 0 { return Err(format!("cuMemcpyHtoD(insts) failed rc={rc}")); }
                }

                let mut nf_u32 = nf as u32;
                let mut abi_u32 = abi as u32;
                let mut stride_u32 = stride;
                let block_dim = 64u32;
                let blocks = (nf_u32 + block_dim - 1) / block_dim;
                let kernel = if use_small_kernel { self.k_mir_x86_small } else { self.k_mir_x86 };
                let mut params: [*mut c_void; 7] = [
                    &mut d_funcs as *mut _ as *mut c_void,
                    &mut d_insts as *mut _ as *mut c_void,
                    &mut nf_u32 as *mut _ as *mut c_void,
                    &mut abi_u32 as *mut _ as *mut c_void,
                    &mut stride_u32 as *mut _ as *mut c_void,
                    &mut d_code as *mut _ as *mut c_void,
                    &mut d_meta as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    kernel, blocks, 1, 1, block_dim, 1, 1,
                    0, core::ptr::null_mut(), params.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    let kname = if use_small_kernel { "k_mir_to_x86_64_small" } else { "k_mir_to_x86_64" };
                    return Err(format!("{kname} failed rc={rc}"));
                }
                let rc = (self.api.cu_ctx_synchronize)();
                if rc != 0 { return Err(format!("cuCtxSynchronize failed rc={rc}")); }

                let mut code = vec![0u8; code_bytes];
                let mut metas = vec![CodegenFuncMeta::default(); nf];
                let rc = (self.api.cu_memcpy_dtoh)(code.as_mut_ptr() as *mut c_void, d_code, code_bytes);
                if rc != 0 { return Err(format!("cuMemcpyDtoH(code) failed rc={rc}")); }
                let rc = (self.api.cu_memcpy_dtoh)(metas.as_mut_ptr() as *mut c_void, d_meta, metas_bytes);
                if rc != 0 { return Err(format!("cuMemcpyDtoH(metas) failed rc={rc}")); }

                Ok(CodegenResult { abi, func_names: module.func_names.clone(), metas, code })
            })();

            let _ = (self.api.cu_mem_free)(d_buf);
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
        let n = src.len();
        if n == 0 {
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
        let (
            Some(k_brace_block_scan),
            Some(k_brace_scan_blocks),
            Some(k_fn_span_count_blocks),
            Some(k_u32_scan_blocks),
            Some(k_find_fn_spans_ordered),
            Some(k_parse_fns_gpu),
        ) = (
            self.k_brace_block_scan,
            self.k_brace_scan_blocks,
            self.k_fn_span_count_blocks,
            self.k_u32_scan_blocks,
            self.k_find_fn_spans_ordered,
            self.k_parse_fns_gpu,
        ) else {
            return Ok(None);
        };

        let t0 = std::time::Instant::now();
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

        unsafe {
            let mut d_lex_buf: CuDevicePtr = 0;
            let rc = (self.api.cu_mem_alloc)(&mut d_lex_buf, lex_total_bytes);
            if rc != 0 {
                return Err(format!("cuMemAlloc({lex_total_bytes}) failed rc={rc}"));
            }

            let mut d_src = d_lex_buf;
            let mut d_st = d_lex_buf + off_st as u64;
            let mut d_totals = d_lex_buf + off_totals as u64;
            let mut d_bdeltas = d_lex_buf + off_bdeltas as u64;
            let mut d_blk_starts = d_lex_buf + off_blk_starts as u64;
            let mut d_blk_ends = d_lex_buf + off_blk_ends as u64;
            let mut d_counts = d_lex_buf + off_counts as u64;
            let mut d_starts = d_lex_buf + off_starts as u64;
            let mut d_ends = d_lex_buf + off_ends as u64;

            let res = (|| -> Result<Option<(CodegenResult, f64, f64, f64)>, String> {
                let rc = (self.api.cu_memcpy_htod)(d_src, src.as_ptr() as *const c_void, n);
                if rc != 0 {
                    return Err(format!("cuMemcpyHtoD(src) failed rc={rc}"));
                }

                // Pass 1: DFA block scan
                let mut n_arg1 = n_u32;
                let mut p_pass1: [*mut c_void; 3] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut n_arg1 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_block_scan, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass1.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_block_scan failed rc={rc}"));
                }

                // Pass 2: DFA block prefix scan
                if num_blocks > 1 {
                    let mut nb_arg = num_blocks;
                    let mut p_pass2: [*mut c_void; 2] = [
                        &mut d_totals as *mut _ as *mut c_void,
                        &mut nb_arg as *mut _ as *mut c_void,
                    ];
                    let rc = (self.api.cu_launch_kernel)(
                        self.k_dfa_scan_blocks, 1, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass2.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_dfa_scan_blocks failed rc={rc}"));
                    }
                }

                // Pass 3: DFA apply prefix -> d_st
                let mut n_arg3 = n_u32;
                let mut p_pass3: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_totals as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut n_arg3 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    self.k_dfa_apply_prefix, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass3.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_dfa_apply_prefix failed rc={rc}"));
                }

                // Pass 4: Brace block net delta scan
                let mut n_arg4 = n_u32;
                let mut p_pass4: [*mut c_void; 4] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_st as *mut _ as *mut c_void,
                    &mut d_bdeltas as *mut _ as *mut c_void,
                    &mut n_arg4 as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    k_brace_block_scan, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass4.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_brace_block_scan failed rc={rc}"));
                }

                // Pass 5: Brace block prefix sum
                if num_blocks > 1 {
                    let mut nb_arg5 = num_blocks;
                    let mut p_pass5: [*mut c_void; 2] = [
                        &mut d_bdeltas as *mut _ as *mut c_void,
                        &mut nb_arg5 as *mut _ as *mut c_void,
                    ];
                    let rc = (self.api.cu_launch_kernel)(
                        k_brace_scan_blocks, 1, 1, 1, 256, 1, 1,
                        0, core::ptr::null_mut(), p_pass5.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_brace_scan_blocks failed rc={rc}"));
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
                let rc = (self.api.cu_launch_kernel)(
                    k_fn_span_count_blocks, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass6a.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_fn_span_count_blocks failed rc={rc}"));
                }

                // Pass 6b: Single-block inclusive prefix sum of block counts -> d_counts[0..2]
                let mut nb_arg6b = num_blocks;
                let mut p_pass6b: [*mut c_void; 4] = [
                    &mut d_blk_starts as *mut _ as *mut c_void,
                    &mut d_blk_ends as *mut _ as *mut c_void,
                    &mut nb_arg6b as *mut _ as *mut c_void,
                    &mut d_counts as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(
                    k_u32_scan_blocks, 1, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass6b.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_u32_scan_blocks failed rc={rc}"));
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
                let rc = (self.api.cu_launch_kernel)(
                    k_find_fn_spans_ordered, num_blocks, 1, 1, 256, 1, 1,
                    0, core::ptr::null_mut(), p_pass6c.as_mut_ptr(), core::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("k_find_fn_spans_ordered failed rc={rc}"));
                }

                let rc = (self.api.cu_ctx_synchronize)();
                if rc != 0 {
                    return Err(format!("cuCtxSynchronize failed rc={rc}"));
                }

                // Copy back ONLY 8 bytes (total_starts, total_ends) — zero span D2H/sort/H2D!
                let mut counts = [0u32; 2];
                let rc = (self.api.cu_memcpy_dtoh)(
                    counts.as_mut_ptr() as *mut c_void,
                    d_counts,
                    counts_bytes,
                );
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoH(counts) failed rc={rc}"));
                }
                let start_count = counts[0];
                let end_count = counts[1];
                if start_count == 0
                    || start_count != end_count
                    || start_count > max_fns
                    || end_count > max_fns
                {
                    return Ok(None);
                }
                let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;

                // Phase 2 + Phase 3: Fused back-to-back VRAM parse -> MIR opt -> x86-64 codegen
                let t1 = std::time::Instant::now();
                let nf = start_count as usize;
                let inst_stride = if nf <= 1024 {
                    128u32
                } else {
                    let avg_span = (n as u32) / (nf as u32);
                    ((avg_span / 4) + 24).clamp(48, 128)
                };
                let bytes_per_inst = if self.k_optimize_mir_gpu.is_some() { 12 } else { 18 };
                let code_stride = (((inst_stride * bytes_per_inst) + 128 + 15) & !15).min(65520);

                let funcs_bytes = nf * core::mem::size_of::<MirFuncHeader>();
                let insts_bytes = nf * (inst_stride as usize) * core::mem::size_of::<MirInst>();
                let fail_bytes = core::mem::size_of::<u32>();
                let code_bytes = nf * (code_stride as usize);
                let metas_bytes = nf * core::mem::size_of::<CodegenFuncMeta>();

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
                let compact_total_bytes_sz = if compact_kernels.is_some() {
                    core::mem::size_of::<u32>()
                } else {
                    0
                };
                // Reuse d_insts (dead after k_mir_to_x86_64_small) for compacted code when large enough!
                let reuse_insts_for_compact = insts_bytes >= code_bytes;
                let extra_compact_code_bytes =
                    if compact_kernels.is_some() && !reuse_insts_for_compact {
                        code_bytes
                    } else {
                        0
                    };

                // Buffer 2 (16-byte aligned):
                // [funcs | insts | fail_flag | code | metas | compact_sums | compact_total | opt_compact_code]
                let off_insts = (funcs_bytes + 15) & !15;
                let off_fail = (off_insts + insts_bytes + 15) & !15;
                let off_code = (off_fail + fail_bytes + 15) & !15;
                let off_meta = (off_code + code_bytes + 15) & !15;
                let off_compact_sums = (off_meta + metas_bytes + 15) & !15;
                let off_compact_total = (off_compact_sums + compact_sums_bytes + 15) & !15;
                let off_compact_code = (off_compact_total + compact_total_bytes_sz + 15) & !15;
                let cg_total_bytes = off_compact_code + extra_compact_code_bytes;

                let mut d_cg_buf: CuDevicePtr = 0;
                let rc = (self.api.cu_mem_alloc)(&mut d_cg_buf, cg_total_bytes);
                if rc != 0 {
                    return Err(format!("cuMemAlloc({cg_total_bytes}) failed rc={rc}"));
                }

                let mut d_funcs = d_cg_buf;
                let mut d_insts = d_cg_buf + off_insts as u64;
                let mut d_fail = d_cg_buf + off_fail as u64;
                let mut d_code = d_cg_buf + off_code as u64;
                let mut d_meta = d_cg_buf + off_meta as u64;
                let mut d_compact_sums = d_cg_buf + off_compact_sums as u64;
                let mut d_compact_total = d_cg_buf + off_compact_total as u64;
                let mut d_dst_code = if reuse_insts_for_compact {
                    d_insts
                } else {
                    d_cg_buf + off_compact_code as u64
                };

                let cg_res = (|| -> Result<Option<(CodegenResult, f64, f64, f64)>, String> {
                    let zero_fail = 0u32;
                    let rc = (self.api.cu_memcpy_htod)(
                        d_fail,
                        &zero_fail as *const u32 as *const c_void,
                        fail_bytes,
                    );
                    if rc != 0 {
                        return Err(format!("cuMemcpyHtoD(fail_zero) failed rc={rc}"));
                    }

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
                    let rc = (self.api.cu_launch_kernel)(
                        k_parse_fns_gpu, blocks, 1, 1, block_dim, 1, 1,
                        0, core::ptr::null_mut(), p_parse.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_parse_fns_gpu failed rc={rc}"));
                    }

                    // 2. Back-to-back VRAM MIR optimizer (no host sync barrier)
                    if let Some(k_optimize_mir_gpu) = self.k_optimize_mir_gpu {
                        let mut p_opt: [*mut c_void; 4] = [
                            &mut d_funcs as *mut _ as *mut c_void,
                            &mut d_insts as *mut _ as *mut c_void,
                            &mut nf_u32 as *mut _ as *mut c_void,
                            &mut inst_stride_arg as *mut _ as *mut c_void,
                        ];
                        let rc = (self.api.cu_launch_kernel)(
                            k_optimize_mir_gpu, blocks, 1, 1, block_dim, 1, 1,
                            0, core::ptr::null_mut(), p_opt.as_mut_ptr(), core::ptr::null_mut(),
                        );
                        if rc != 0 {
                            return Err(format!("k_optimize_mir_gpu failed rc={rc}"));
                        }
                    }

                    // 3. Back-to-back VRAM x86-64 codegen on Stream 0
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
                    let rc = (self.api.cu_launch_kernel)(
                        self.k_mir_x86_small, blocks, 1, 1, block_dim, 1, 1,
                        0, core::ptr::null_mut(), p_cg.as_mut_ptr(), core::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("k_mir_to_x86_64_small failed rc={rc}"));
                    }

                    // 4. Back-to-back 2-pass VRAM code compaction on Stream 0 (16-byte aligned)
                    if let Some((k_sums, k_scan, k_copy)) = compact_kernels {
                        let mut p_csums: [*mut c_void; 3] = [
                            &mut d_meta as *mut _ as *mut c_void,
                            &mut nf_u32 as *mut _ as *mut c_void,
                            &mut d_compact_sums as *mut _ as *mut c_void,
                        ];
                        let rc = (self.api.cu_launch_kernel)(
                            k_sums, compact_blocks, 1, 1, 256, 1, 1,
                            0, core::ptr::null_mut(), p_csums.as_mut_ptr(), core::ptr::null_mut(),
                        );
                        if rc != 0 {
                            return Err(format!("k_compact_code_block_sums failed rc={rc}"));
                        }

                        let mut cb_arg = compact_blocks;
                        let mut p_cscan: [*mut c_void; 3] = [
                            &mut d_compact_sums as *mut _ as *mut c_void,
                            &mut cb_arg as *mut _ as *mut c_void,
                            &mut d_compact_total as *mut _ as *mut c_void,
                        ];
                        let rc = (self.api.cu_launch_kernel)(
                            k_scan, 1, 1, 1, 256, 1, 1,
                            0, core::ptr::null_mut(), p_cscan.as_mut_ptr(), core::ptr::null_mut(),
                        );
                        if rc != 0 {
                            return Err(format!("k_compact_code_scan_blocks failed rc={rc}"));
                        }

                        let mut p_ccopy: [*mut c_void; 6] = [
                            &mut d_code as *mut _ as *mut c_void,
                            &mut stride_u32 as *mut _ as *mut c_void,
                            &mut d_meta as *mut _ as *mut c_void,
                            &mut d_compact_sums as *mut _ as *mut c_void,
                            &mut nf_u32 as *mut _ as *mut c_void,
                            &mut d_dst_code as *mut _ as *mut c_void,
                        ];
                        let rc = (self.api.cu_launch_kernel)(
                            k_copy, compact_blocks, 1, 1, 256, 1, 1,
                            0, core::ptr::null_mut(), p_ccopy.as_mut_ptr(), core::ptr::null_mut(),
                        );
                        if rc != 0 {
                            return Err(format!("k_compact_code_copy failed rc={rc}"));
                        }
                    }

                    let rc = (self.api.cu_ctx_synchronize)();
                    if rc != 0 {
                        return Err(format!("cuCtxSynchronize(e2e) failed rc={rc}"));
                    }

                    let mut fail_flag = 0u32;
                    let rc = (self.api.cu_memcpy_dtoh)(
                        &mut fail_flag as *mut u32 as *mut c_void,
                        d_fail,
                        fail_bytes,
                    );
                    if rc != 0 {
                        return Err(format!("cuMemcpyDtoH(fail_flag) failed rc={rc}"));
                    }
                    if fail_flag != 0 {
                        return Ok(None);
                    }

                    let mut metas = vec![CodegenFuncMeta::default(); nf];
                    let rc = (self.api.cu_memcpy_dtoh)(
                        metas.as_mut_ptr() as *mut c_void,
                        d_meta,
                        metas_bytes,
                    );
                    if rc != 0 {
                        return Err(format!("cuMemcpyDtoH(metas) failed rc={rc}"));
                    }
                    if metas.iter().any(|m| m.status != 0) {
                        return Ok(None);
                    }

                    let code = if compact_kernels.is_some() {
                        let mut total_compact_bytes = 0u32;
                        let rc = (self.api.cu_memcpy_dtoh)(
                            &mut total_compact_bytes as *mut u32 as *mut c_void,
                            d_compact_total,
                            compact_total_bytes_sz,
                        );
                        if rc != 0 {
                            return Err(format!("cuMemcpyDtoH(total_compact_bytes) failed rc={rc}"));
                        }
                        let compact_len = total_compact_bytes as usize;
                        if compact_len > code_bytes {
                            return Err(format!(
                                "compact_len ({compact_len}) exceeds code_bytes ({code_bytes})"
                            ));
                        }
                        let mut buf = vec![0u8; compact_len];
                        if compact_len > 0 {
                            let rc = (self.api.cu_memcpy_dtoh)(
                                buf.as_mut_ptr() as *mut c_void,
                                d_dst_code,
                                compact_len,
                            );
                            if rc != 0 {
                                return Err(format!("cuMemcpyDtoH(compact_code) failed rc={rc}"));
                            }
                        }
                        buf
                    } else {
                        let mut buf = vec![0u8; code_bytes];
                        let rc = (self.api.cu_memcpy_dtoh)(
                            buf.as_mut_ptr() as *mut c_void,
                            d_code,
                            code_bytes,
                        );
                        if rc != 0 {
                            return Err(format!("cuMemcpyDtoH(code) failed rc={rc}"));
                        }
                        buf
                    };

                    // Copy only fn_starts (4 bytes/fn) to extract function names
                    let mut starts = vec![0u32; nf];
                    let rc = (self.api.cu_memcpy_dtoh)(
                        starts.as_mut_ptr() as *mut c_void,
                        d_starts,
                        nf * core::mem::size_of::<u32>(),
                    );
                    if rc != 0 {
                        return Err(format!("cuMemcpyDtoH(fn_starts) failed rc={rc}"));
                    }

                    let mut func_names = Vec::with_capacity(nf);
                    for &s in &starts {
                        match extract_fn_name_from_start(src, s) {
                            Some(name) => func_names.push(name),
                            None => return Ok(None),
                        }
                    }

                    let cg_ms = t1.elapsed().as_secs_f64() * 1000.0;

                    Ok(Some((
                        CodegenResult {
                            abi,
                            func_names,
                            metas,
                            code,
                        },
                        lex_ms,
                        0.0,
                        cg_ms,
                    )))
                })();

                let _ = (self.api.cu_mem_free)(d_cg_buf);
                cg_res
            })();

            let _ = (self.api.cu_mem_free)(d_lex_buf);
            res
        }
    }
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

impl Drop for GpuCompilerContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cu_module_unload)(self.module);
            let _ = (self.api.cu_ctx_destroy)(self.ctx);
        }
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
}
