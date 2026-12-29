//! Zero-dependency dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) runner
//! for `gpurustc_kernels.fatbin` / `gpurustc_kernels.ptx`. Works identically on Native NVIDIA and GCL6 drivers.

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

pub struct GpuCompilerContext {
    api: CudaApi,
    ctx: CuContext,
    module: CuModule,
    k_dfa_block_scan: CuFunction,
    k_dfa_scan_blocks: CuFunction,
    k_dfa_apply_prefix: CuFunction,
    k_token_stats: CuFunction,
    k_mir_x86: CuFunction,
    k_mir_x86_small: CuFunction,
    pub device_name: String,
}

impl GpuCompilerContext {
    /// Initialize CUDA device 0 and load a `.fatbin` (precompiled SASS + PTX fallback)
    /// or `.ptx` kernel module.
    #[cfg(windows)]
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
}

impl Drop for GpuCompilerContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cu_module_unload)(self.module);
            let _ = (self.api.cu_ctx_destroy)(self.ctx);
        }
    }
}
