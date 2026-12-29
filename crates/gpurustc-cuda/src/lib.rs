//! Zero-dependency dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) runner
//! for `gpurustc_kernels.ptx`. Works identically on Native NVIDIA and GCL6 drivers.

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
    k_dfa_init: CuFunction,
    k_dfa_step: CuFunction,
    k_dfa_extract: CuFunction,
    k_mir_x86: CuFunction,
    pub device_name: String,
}

impl GpuCompilerContext {
    /// Initialize CUDA device 0 and load `gpurustc_kernels.ptx`.
    #[cfg(windows)]
    pub fn try_new(ptx_path: &Path) -> Result<Self, String> {
        let ptx_bytes = std::fs::read(ptx_path)
            .map_err(|e| format!("failed to read PTX {}: {e}", ptx_path.display()))?;
        let mut ptx_z = ptx_bytes;
        ptx_z.push(0);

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
            let rc = (api.cu_module_load_data)(&mut module, ptx_z.as_ptr() as *const c_void);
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

            Ok(Self {
                k_dfa_init: get_fn("k_dfa_monoid_init")?,
                k_dfa_step: get_fn("k_dfa_monoid_step")?,
                k_dfa_extract: get_fn("k_dfa_extract_states")?,
                k_mir_x86: get_fn("k_mir_to_x86_64")?,
                api, ctx, module, device_name,
            })
        }
    }

    /// Run the 9-state DFA monoid parallel lexer on CUDA cores.
    pub fn dfa_lex_gpu(&self, src: &[u8]) -> Result<Vec<u8>, String> {
        let n = src.len();
        if n == 0 { return Ok(Vec::new()); }
        let n_u32 = n as u32;
        let blocks = (n_u32 + 255) / 256;
        unsafe {
            let mut d_src: CuDevicePtr = 0;
            let mut d_a: CuDevicePtr = 0;
            let mut d_b: CuDevicePtr = 0;
            let mut d_st: CuDevicePtr = 0;
            (self.api.cu_mem_alloc)(&mut d_src, n);
            (self.api.cu_mem_alloc)(&mut d_a, n * 9);
            (self.api.cu_mem_alloc)(&mut d_b, n * 9);
            (self.api.cu_mem_alloc)(&mut d_st, n);
            (self.api.cu_memcpy_htod)(d_src, src.as_ptr() as *const c_void, n);

            let mut p_init: [*mut c_void; 3] = [
                &mut d_src as *mut _ as *mut c_void,
                &mut d_a as *mut _ as *mut c_void,
                &mut { n_u32 } as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(self.k_dfa_init, blocks, 1, 1, 256, 1, 1, 0, core::ptr::null_mut(), p_init.as_mut_ptr(), core::ptr::null_mut());
            if rc != 0 { return Err(format!("k_dfa_monoid_init failed rc={rc}")); }

            let mut step = 1u32;
            let mut cur_a = true;
            while (step as usize) < n {
                let mut in_p = if cur_a { d_a } else { d_b };
                let mut out_p = if cur_a { d_b } else { d_a };
                let mut n_arg = n_u32;
                let mut s_arg = step;
                let mut p_step: [*mut c_void; 4] = [
                    &mut in_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut n_arg as *mut _ as *mut c_void,
                    &mut s_arg as *mut _ as *mut c_void,
                ];
                let rc = (self.api.cu_launch_kernel)(self.k_dfa_step, blocks, 1, 1, 256, 1, 1, 0, core::ptr::null_mut(), p_step.as_mut_ptr(), core::ptr::null_mut());
                if rc != 0 { return Err(format!("k_dfa_monoid_step failed rc={rc}")); }
                cur_a = !cur_a;
                step <<= 1;
            }

            let mut fin_p = if cur_a { d_a } else { d_b };
            let mut n_arg = n_u32;
            let mut p_ext: [*mut c_void; 3] = [
                &mut fin_p as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut n_arg as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(self.k_dfa_extract, blocks, 1, 1, 256, 1, 1, 0, core::ptr::null_mut(), p_ext.as_mut_ptr(), core::ptr::null_mut());
            if rc != 0 { return Err(format!("k_dfa_extract_states failed rc={rc}")); }
            (self.api.cu_ctx_synchronize)();

            let mut out = vec![0u8; n];
            (self.api.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, d_st, n);
            let _ = (self.api.cu_mem_free)(d_src);
            let _ = (self.api.cu_mem_free)(d_a);
            let _ = (self.api.cu_mem_free)(d_b);
            let _ = (self.api.cu_mem_free)(d_st);
            Ok(out)
        }
    }

    /// Compile all functions in a `MirModule` in parallel on CUDA cores (1 thread per function).
    pub fn codegen_module_gpu(&self, module: &MirModule, abi: TargetAbi) -> Result<CodegenResult, String> {
        let nf = module.funcs.len();
        if nf == 0 {
            return Ok(CodegenResult { abi, func_names: Vec::new(), metas: Vec::new(), code: Vec::new() });
        }
        let max_insts = module.funcs.iter().map(|f| f.inst_count).max().unwrap_or(1) as usize;
        let stride = ((max_insts * 36 + 128 + 15) & !15) as u32;
        let code_bytes = nf * stride as usize;
        let funcs_bytes = nf * core::mem::size_of::<MirFuncHeader>();
        let insts_bytes = module.insts.len().max(1) * core::mem::size_of::<MirInst>();
        let metas_bytes = nf * core::mem::size_of::<CodegenFuncMeta>();

        unsafe {
            let (mut d_funcs, mut d_insts, mut d_code, mut d_meta) = (0u64, 0u64, 0u64, 0u64);
            (self.api.cu_mem_alloc)(&mut d_funcs, funcs_bytes);
            (self.api.cu_mem_alloc)(&mut d_insts, insts_bytes);
            (self.api.cu_mem_alloc)(&mut d_code, code_bytes);
            (self.api.cu_mem_alloc)(&mut d_meta, metas_bytes);

            (self.api.cu_memcpy_htod)(d_funcs, module.funcs.as_ptr() as *const c_void, funcs_bytes);
            if !module.insts.is_empty() {
                (self.api.cu_memcpy_htod)(d_insts, module.insts.as_ptr() as *const c_void, insts_bytes);
            }

            let mut nf_u32 = nf as u32;
            let mut abi_u32 = abi as u32;
            let mut stride_u32 = stride;
            let blocks = (nf_u32 + 127) / 128;
            let mut params: [*mut c_void; 7] = [
                &mut d_funcs as *mut _ as *mut c_void,
                &mut d_insts as *mut _ as *mut c_void,
                &mut nf_u32 as *mut _ as *mut c_void,
                &mut abi_u32 as *mut _ as *mut c_void,
                &mut stride_u32 as *mut _ as *mut c_void,
                &mut d_code as *mut _ as *mut c_void,
                &mut d_meta as *mut _ as *mut c_void,
            ];
            let rc = (self.api.cu_launch_kernel)(self.k_mir_x86, blocks, 1, 1, 128, 1, 1, 0, core::ptr::null_mut(), params.as_mut_ptr(), core::ptr::null_mut());
            if rc != 0 { return Err(format!("k_mir_to_x86_64 failed rc={rc}")); }
            (self.api.cu_ctx_synchronize)();

            let mut code = vec![0u8; code_bytes];
            let mut metas = vec![CodegenFuncMeta::default(); nf];
            (self.api.cu_memcpy_dtoh)(code.as_mut_ptr() as *mut c_void, d_code, code_bytes);
            (self.api.cu_memcpy_dtoh)(metas.as_mut_ptr() as *mut c_void, d_meta, metas_bytes);

            let _ = (self.api.cu_mem_free)(d_funcs);
            let _ = (self.api.cu_mem_free)(d_insts);
            let _ = (self.api.cu_mem_free)(d_code);
            let _ = (self.api.cu_mem_free)(d_meta);

            Ok(CodegenResult { abi, func_names: module.func_names.clone(), metas, code })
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
