//! Native `rustc +nightly -Z codegen-backend` plugin for `gpurustc`.
//!
//! Reads `rustc_middle::mir::Body` directly from memory (zero `--emit=mir` text
//! serialization), lowers eligible scalar/pointer/MCU functions into
//! `gpurustc_ir::MirModule`, compiles them via GPU (`CUDA`/`HIP`) or CPU oracle,
//! and emits standard COFF `.obj` / ELF64 `.o` / ELF32 `.o` directly into
//! `rustc`'s linker pipeline. Crates containing unsupported items cleanly fall
//! back to `rustc_codegen_llvm`.
#![feature(rustc_private)]
#![allow(internal_features)]

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_codegen_llvm;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_driver;
extern crate rustc_hir;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_target;

mod daemon_client;
mod mir_lower;

use std::any::Any;
use std::path::PathBuf;
use std::time::Instant;

use gpurustc_codegen::{
    codegen_module_cpu, optimize_mir_module_with_level, strip_64bit_norm_for_mcu_abi,
    write_object_file,
};
use gpurustc_cuda::{ActiveGpuBackend, GpuBackend, GpuCompilerPool};
use gpurustc_ir::{CodegenResult, MirModule, OptLevel, TargetAbi};
use rustc_codegen_llvm::LlvmCodegenBackend;
use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModule, CompiledModules, CrateInfo, ModuleKind, TargetConfig};
use rustc_metadata::EncodedMetadata;
use rustc_middle::dep_graph::IncrCompSession;
use rustc_middle::ty::TyCtxt;
use rustc_middle::util::Providers;
use rustc_session::config::{OptLevel as RustcOpt, OutputFilenames};
use rustc_session::output::OutputType;
use rustc_session::{CodegenBackendInit, EarlySession, Session};

pub struct GpuRustcBackend {
    fallback: Box<dyn CodegenBackend>,
}

struct GpuPendingModules(CompiledModules);

#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(GpuRustcBackend {
        fallback: LlvmCodegenBackend::new(),
    })
}

fn target_abi_for_session(sess: &Session) -> TargetAbi {
    let triple = sess.target.llvm_target.as_ref();
    if let Some(abi) = TargetAbi::from_target_triple(triple) {
        return abi;
    }
    match sess.target.arch {
        rustc_target::spec::Arch::RiscV32 => TargetAbi::Riscv32Imac,
        rustc_target::spec::Arch::Arm if triple.contains("v6m") => TargetAbi::Thumbv6m,
        rustc_target::spec::Arch::Arm => TargetAbi::Thumbv7em,
        _ => TargetAbi::host_default(),
    }
}

fn opt_level_for_session(sess: &Session) -> OptLevel {
    match sess.opts.optimize {
        RustcOpt::No => OptLevel::O0,
        RustcOpt::Less => OptLevel::O1,
        RustcOpt::More | RustcOpt::Aggressive => OptLevel::O2,
        RustcOpt::Size | RustcOpt::SizeMin => OptLevel::Os,
    }
}

fn find_kernel_binary(backend: ActiveGpuBackend) -> Option<PathBuf> {
    let env_key = match backend {
        ActiveGpuBackend::Cuda => "GPURUSTC_FATBIN",
        ActiveGpuBackend::Hip => "GPURUSTC_HSACO",
    };
    if let Ok(p) = std::env::var(env_key) {
        let pb = PathBuf::from(p.trim());
        if pb.is_file() {
            return Some(pb);
        }
    }
    let fname = match backend {
        ActiveGpuBackend::Cuda => "gpurustc_kernels.fatbin",
        ActiveGpuBackend::Hip => "gpurustc_kernels.hsaco",
    };
    let candidates = [
        PathBuf::from("cuda").join(fname),
        PathBuf::from(fname),
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("cuda")
            .join(fname),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn verify_gpu_vs_cpu_obj(
    module: &MirModule,
    abi: TargetAbi,
    gres: &CodegenResult,
) -> Result<(), String> {
    let cres = codegen_module_cpu(module, abi)?;
    if gres.metas.len() != cres.metas.len() || gres.func_names.len() != cres.func_names.len() {
        return Err(format!(
            "GPU vs CPU meta count mismatch: gpu={} cpu={}",
            gres.metas.len(),
            cres.metas.len()
        ));
    }
    for (i, (gm, cm)) in gres.metas.iter().zip(cres.metas.iter()).enumerate() {
        if gm.status != cm.status || gm.code_len != cm.code_len {
            return Err(format!(
                "GPU vs CPU meta mismatch on fn {i} ({}): gpu=({},{}) cpu=({},{})",
                gres.func_names[i], gm.status, gm.code_len, cm.status, cm.code_len
            ));
        }
    }
    let g_obj = write_object_file(gres)?;
    let c_obj = write_object_file(&cres)?;
    if g_obj != c_obj {
        let first_diff = g_obj
            .iter()
            .zip(c_obj.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(g_obj.len().min(c_obj.len()));
        return Err(format!(
            "GPU vs CPU object mismatch (gpu={} B, cpu={} B, first_diff={first_diff})",
            g_obj.len(),
            c_obj.len()
        ));
    }
    Ok(())
}

fn compile_mir_module(
    crate_name: &str,
    module: &MirModule,
    abi: TargetAbi,
    opt_level: OptLevel,
) -> Result<(CodegenResult, String, f64), String> {
    let mode = std::env::var("GPURUSTC_BACKEND").unwrap_or_else(|_| "auto".to_string());
    let mode_lc = mode.trim().to_ascii_lowercase();
    let gpu_pref = GpuBackend::parse(
        std::env::var("GPURUSTC_GPU_BACKEND")
            .as_deref()
            .unwrap_or("auto"),
    )
    .unwrap_or(GpuBackend::Auto);
    let gpu_spec = std::env::var("GPURUSTC_GPUS").unwrap_or_else(|_| "all".to_string());

    let t0 = Instant::now();
    if mode_lc == "cpu" {
        let res = codegen_module_cpu(module, abi)?;
        return Ok((res, "CPU".to_string(), t0.elapsed().as_secs_f64() * 1000.0));
    }

    let forced_gpu = matches!(mode_lc.as_str(), "gpu" | "cuda" | "hip" | "verify");

    // 1) Try warm `gpurustc daemon` first (zero CUDA/HIP init overhead across crates).
    if let Some((gres, label, cg_ms, cache_mode)) = daemon_client::try_codegen_via_daemon(
        crate_name,
        module,
        abi,
        opt_level,
        false,
        forced_gpu,
        false,
    ) {
        if mode_lc == "verify" {
            verify_gpu_vs_cpu_obj(module, abi, &gres)?;
        }
        let suffix = if cache_mode == 1 { "+cache" } else { "" };
        return Ok((gres, format!("daemon:{label}{suffix}"), cg_ms));
    }

    // 2) Without a warm daemon in `auto` mode, avoid ~177 ms cold GPU context init on tiny crates.
    if mode_lc == "auto" {
        let threshold = std::env::var("GPURUSTC_CPU_THRESHOLD")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(512);
        if module.funcs.len() < threshold {
            let res = codegen_module_cpu(module, abi)?;
            return Ok((
                res,
                "CPU-auto".to_string(),
                t0.elapsed().as_secs_f64() * 1000.0,
            ));
        }
    }

    let pool_res = GpuCompilerPool::try_new_auto(
        find_kernel_binary(ActiveGpuBackend::Cuda).as_deref(),
        find_kernel_binary(ActiveGpuBackend::Hip).as_deref(),
        &gpu_spec,
        gpu_pref,
    );
    match pool_res {
        Ok(pool) => {
            let t_cg = Instant::now();
            let gres = pool.codegen_module_multi_gpu(module, abi)?;
            let cg_ms = t_cg.elapsed().as_secs_f64() * 1000.0;
            if mode_lc == "verify" {
                verify_gpu_vs_cpu_obj(module, abi, &gres)?;
            }
            Ok((gres, pool.label(), cg_ms))
        }
        Err(e) if forced_gpu => Err(format!("GPU requested ({mode}) but unavailable: {e}")),
        Err(_) => {
            let res = codegen_module_cpu(module, abi)?;
            Ok((
                res,
                "CPU-fallback".to_string(),
                t0.elapsed().as_secs_f64() * 1000.0,
            ))
        }
    }
}

fn try_compile_crate<'tcx>(tcx: TyCtxt<'tcx>) -> Result<CompiledModules, String> {
    if std::env::var("GPURUSTC_DISABLE").as_deref() == Ok("1") {
        return Err("disabled via GPURUSTC_DISABLE=1".into());
    }
    let t_total = Instant::now();
    let sess = tcx.sess;
    let abi = target_abi_for_session(sess);
    let opt_level = opt_level_for_session(sess);
    let stats_on = std::env::var("GPURUSTC_BACKEND_STATS").as_deref() == Ok("1");

    let t_lower = Instant::now();
    let (mut module, num_fns) = mir_lower::lower_crate_mono_items(tcx, abi)?;
    let lower_ms = t_lower.elapsed().as_secs_f64() * 1000.0;
    if num_fns == 0 {
        return Err("no eligible functions in crate".into());
    }

    let t_opt = Instant::now();
    optimize_mir_module_with_level(&mut module, opt_level);
    if abi.is_mcu() && opt_level != OptLevel::O0 {
        strip_64bit_norm_for_mcu_abi(&mut module, abi);
    }
    let opt_ms = t_opt.elapsed().as_secs_f64() * 1000.0;

    let crate_name = tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).to_string();
    let (res, backend_label, cg_ms) = compile_mir_module(&crate_name, &module, abi, opt_level)?;

    let t_emit = Instant::now();
    let obj_bytes = write_object_file(&res)?;
    let obj_len = obj_bytes.len();
    let text_len = res.code.len();

    let outputs = tcx.output_filenames(());
    let obj_path = if outputs.outputs.contains_key(&OutputType::Object)
        && !outputs.outputs.should_link()
    {
        match outputs.path(OutputType::Object) {
            rustc_session::config::OutFileName::Real(p) => p,
            _ => outputs.temp_path_for_cgu(OutputType::Object, &crate_name),
        }
    } else {
        outputs.temp_path_for_cgu(OutputType::Object, &crate_name)
    };
    if let Some(parent) = obj_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    std::fs::write(&obj_path, &obj_bytes)
        .map_err(|e| format!("write {}: {e}", obj_path.display()))?;
    let emit_ms = t_emit.elapsed().as_secs_f64() * 1000.0;

    if stats_on {
        eprintln!(
            "[gpurustc-backend] crate={crate_name} backend={backend_label} target={} opt={} funcs={num_fns} lower={lower_ms:.2}ms opt={opt_ms:.2}ms codegen={cg_ms:.2}ms emit={emit_ms:.2}ms total={:.2}ms text={text_len}B obj={obj_len}B",
            abi.short_name(),
            opt_level.as_flag_str(),
            t_total.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let cgu_module = CompiledModule {
        name: crate_name,
        kind: ModuleKind::Regular,
        object: Some(obj_path),
        global_asm_object: None,
        dwarf_object: None,
        bytecode: None,
        assembly: None,
        llvm_ir: None,
    };
    Ok(CompiledModules {
        modules: vec![cgu_module],
        allocator_module: None,
    })
}

impl CodegenBackend for GpuRustcBackend {
    fn name(&self) -> &'static str {
        "gpurustc"
    }

    fn init(&mut self, sess: &EarlySession) -> (CodegenBackendInit, TargetConfig) {
        self.fallback.init(sess)
    }

    fn provide(&self, providers: &mut Providers) {
        self.fallback.provide(providers);
    }

    fn target_cpu(&self, sess: &Session) -> String {
        self.fallback.target_cpu(sess)
    }

    fn codegen_crate<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Box<dyn Any> {
        match try_compile_crate(tcx) {
            Ok(compiled) => Box::new(GpuPendingModules(compiled)),
            Err(reason) => {
                if std::env::var("GPURUSTC_BACKEND_STATS").as_deref() == Ok("1") {
                    let cn = tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE);
                    eprintln!("[gpurustc-backend] crate={cn} fallback=llvm reason={reason}");
                }
                self.fallback.codegen_crate(tcx)
            }
        }
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&mut IncrCompSession>,
    ) -> Box<dyn Any> {
        if ongoing_codegen.is::<GpuPendingModules>() {
            ongoing_codegen
        } else {
            self.fallback
                .join_codegen(ongoing_codegen, sess, incr_comp_session)
        }
    }

    fn perform_lto(
        &self,
        pending_lto: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&mut IncrCompSession>,
        crate_info: &CrateInfo,
        output_filenames: &OutputFilenames,
    ) -> CompiledModules {
        match pending_lto.downcast::<GpuPendingModules>() {
            Ok(boxed) => boxed.0,
            Err(other) => self.fallback.perform_lto(
                other,
                sess,
                incr_comp_session,
                crate_info,
                output_filenames,
            ),
        }
    }

    fn link(
        &self,
        sess: &Session,
        compiled_modules: CompiledModules,
        crate_info: CrateInfo,
        metadata: EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        self.fallback
            .link(sess, compiled_modules, crate_info, metadata, outputs);
    }
}
