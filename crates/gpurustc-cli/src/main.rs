mod doctor;
mod mir_import;
mod wrapper;

use std::path::{Path, PathBuf};
use std::time::Instant;
use gpurustc_codegen::{codegen_module_cpu, optimize_mir_module, write_coff_x64, write_elf64_x86_64};
use gpurustc_cuda::GpuCompilerContext;
use gpurustc_frontend::Parser;
use gpurustc_ir::{CodegenResult, MirModule, TargetAbi, TokenKind};
use gpurustc_lexer::{dfa_monoid_scan_states, tokens_from_states};

fn find_kernel_binary() -> PathBuf {
    if let Ok(env_path) = std::env::var("GPURUSTC_KERNEL_PATH") {
        let p = PathBuf::from(env_path);
        if p.exists() {
            return p;
        }
    }
    let rel_candidates = [
        "cuda/gpurustc_kernels.fatbin",
        "gpurustc_kernels.fatbin",
        "cuda/gpurustc_kernels.ptx",
        "gpurustc_kernels.ptx",
    ];
    for rel in &rel_candidates {
        let p = PathBuf::from(rel);
        if p.exists() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            for rel in &rel_candidates {
                let p = anc.join(rel);
                if p.exists() {
                    return p;
                }
            }
        }
    }
    PathBuf::from("cuda/gpurustc_kernels.ptx")
}

fn compile_bytes(
    src: &[u8],
    backend: &str,
    abi: TargetAbi,
    optimize: bool,
) -> Result<(CodegenResult, String, f64, f64, f64), String> {
    let gpu = init_gpu_for_backend(backend)?;

    // Fast path: 100% VRAM-resident GPU E2E pipeline (DFA + brace spans + k_parse_fns_gpu + k_mir_to_x86_64_small)
    // with zero MIR host roundtrip. Automatically falls back if any function uses unsupported syntax.
    if backend != "verify" {
        if let Some(ref g) = gpu {
            if let Ok(Some((res, lex_ms, parse_ms, cg_ms))) = g.compile_source_gpu_e2e(src, abi) {
                let label = format!("GPU ({}) [100% VRAM E2E]", g.device_name);
                return Ok((res, label, lex_ms, parse_ms, cg_ms));
            }
        }
    }

    let (mut module, lex_ms, parse_ms) = if let Some(ref g) = gpu {
        if backend != "verify" {
            // Fast GPU path: 3-pass DFA + 3-pass brace-depth fn-span finder in VRAM (zero states D2H)
            // followed by parallel per-function slice parsing (zero global Vec<Token>).
            let t0 = Instant::now();
            if let Ok(spans) = g.find_fn_spans_gpu(src) {
                if !spans.is_empty() {
                    let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let t1 = Instant::now();
                    let mut module = gpurustc_frontend::parse_source_from_fn_spans(src, &spans)?;
                    if optimize {
                        optimize_mir_module(&mut module);
                    }
                    let parse_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    (module, lex_ms, parse_ms)
                } else {
                    let states = g.dfa_lex_gpu(src)?;
                    let toks = tokens_from_states(src, &states);
                    let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let t1 = Instant::now();
                    let mut module = Parser::new(src, &toks).parse_module()?;
                    if optimize {
                        optimize_mir_module(&mut module);
                    }
                    let parse_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    (module, lex_ms, parse_ms)
                }
            } else {
                let states = g.dfa_lex_gpu(src)?;
                let toks = tokens_from_states(src, &states);
                let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let t1 = Instant::now();
                let mut module = Parser::new(src, &toks).parse_module()?;
                if optimize {
                    optimize_mir_module(&mut module);
                }
                let parse_ms = t1.elapsed().as_secs_f64() * 1000.0;
                (module, lex_ms, parse_ms)
            }
        } else {
            let t0 = Instant::now();
            let gs = g.dfa_lex_gpu(src)?;
            let cs = dfa_monoid_scan_states(src);
            if gs != cs {
                return Err("GPU DFA states != CPU oracle!".into());
            }
            let toks = tokens_from_states(src, &gs);
            let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let mut module = Parser::new(src, &toks).parse_module()?;
            if optimize {
                optimize_mir_module(&mut module);
            }
            let parse_ms = t1.elapsed().as_secs_f64() * 1000.0;
            (module, lex_ms, parse_ms)
        }
    } else {
        let t0 = Instant::now();
        let states = dfa_monoid_scan_states(src);
        let toks = tokens_from_states(src, &states);
        let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let mut module = Parser::new(src, &toks).parse_module()?;
        if optimize {
            optimize_mir_module(&mut module);
        }
        let parse_ms = t1.elapsed().as_secs_f64() * 1000.0;
        (module, lex_ms, parse_ms)
    };
    let _ = &mut module;

    let t2 = Instant::now();
    let res = if let Some(ref g) = gpu {
        let gres = g.codegen_module_gpu(&module, abi)?;
        if backend == "verify" {
            let cres = codegen_module_cpu(&module, abi)?;
            for (i, gm) in gres.metas.iter().enumerate() {
                let cm = cres.metas[i];
                let gb = &gres.code[gm.code_offset as usize..(gm.code_offset + gm.code_len) as usize];
                let cb = &cres.code[cm.code_offset as usize..(cm.code_offset + cm.code_len) as usize];
                if gm.status != 0 || gb != cb {
                    return Err(format!(
                        "GPU x86-64 mismatch on fn '{}' (status={}, gpu_len={}, cpu_len={})",
                        module.func_names[i],
                        gm.status,
                        gb.len(),
                        cb.len()
                    ));
                }
            }
        }
        gres
    } else {
        codegen_module_cpu(&module, abi)?
    };
    let cg_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let label = match gpu {
        Some(ref g) => format!("GPU ({})", g.device_name),
        None => "CPU-oracle".to_string(),
    };
    Ok((res, label, lex_ms, parse_ms, cg_ms))
}

fn generate_bench_source(num_funcs: usize) -> String {
    let mut s = String::with_capacity(num_funcs.saturating_mul(180));
    for i in 0..num_funcs {
        let k = (i % 97) + 3;
        s.push_str(&format!(
            "pub fn f_{i}(a: i64, b: i64) -> i64 {{\n    let mut acc = a + {k};\n    let mut i = 0;\n    while i < 4 {{\n        acc += (b ^ i) + a;\n        i += 1;\n    }}\n    return acc;\n}}\n"
        ));
    }
    s
}

/// Allocate executable memory once and time `iters` invocations of a compiled
/// x86-64 function without counting `VirtualAlloc`/`VirtualFree` overhead.
#[cfg(windows)]
fn jit_bench_i64(
    res: &CodegenResult,
    fn_name: &str,
    args: &[i64],
    iters: usize,
) -> Result<(i64, f64), String> {
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut u8, size: usize, fl_alloc: u32, fl_prot: u32) -> *mut u8;
        fn VirtualFree(addr: *mut u8, size: usize, fl_free: u32) -> i32;
    }
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const MEM_RELEASE: u32 = 0x8000;

    let idx = res
        .func_names
        .iter()
        .position(|n| n == fn_name)
        .ok_or_else(|| format!("function '{fn_name}' not found"))?;
    let meta = res.metas[idx];
    if meta.status != 0 {
        return Err(format!(
            "function '{fn_name}' failed codegen with status {}",
            meta.status
        ));
    }
    let alloc_sz = res.code.len().max(4096);
    let iters = iters.max(1);

    unsafe {
        let mem = VirtualAlloc(
            core::ptr::null_mut(),
            alloc_sz,
            MEM_COMMIT_RESERVE,
            PAGE_EXECUTE_READWRITE,
        );
        if mem.is_null() {
            return Err("VirtualAlloc failed".into());
        }
        core::ptr::copy_nonoverlapping(res.code.as_ptr(), mem, res.code.len());
        let entry = mem.add(meta.code_offset as usize);
        let f: extern "C" fn(i64, i64, i64, i64) -> i64 = core::mem::transmute(entry);
        let a0 = *args.first().unwrap_or(&0);
        let a1 = *args.get(1).unwrap_or(&0);
        let a2 = *args.get(2).unwrap_or(&0);
        let a3 = *args.get(3).unwrap_or(&0);

        // Warmup call to verify return value and warm instruction cache
        let expected = std::hint::black_box(f(
            std::hint::black_box(a0),
            std::hint::black_box(a1),
            std::hint::black_box(a2),
            std::hint::black_box(a3),
        ));

        let t0 = Instant::now();
        let mut last = expected;
        for _ in 0..iters {
            last = std::hint::black_box(f(
                std::hint::black_box(a0),
                std::hint::black_box(a1),
                std::hint::black_box(a2),
                std::hint::black_box(a3),
            ));
        }
        let exec_ms = t0.elapsed().as_secs_f64() * 1000.0;
        VirtualFree(mem, 0, MEM_RELEASE);
        Ok((last, exec_ms))
    }
}

fn init_gpu_for_backend(backend: &str) -> Result<Option<GpuCompilerContext>, String> {
    if backend == "cpu" {
        Ok(None)
    } else {
        match GpuCompilerContext::try_new(&find_kernel_binary()) {
            Ok(ctx) => Ok(Some(ctx)),
            Err(e) if backend == "gpu" || backend == "verify" => {
                Err(format!("GPU requested but unavailable: {e}"))
            }
            Err(_) => Ok(None),
        }
    }
}

pub(crate) fn codegen_mir_module(
    module: &MirModule,
    backend: &str,
    abi: TargetAbi,
) -> Result<(CodegenResult, String, f64), String> {
    let gpu = init_gpu_for_backend(backend)?;
    let t0 = Instant::now();
    let res = if let Some(ref g) = gpu {
        let gres = g.codegen_module_gpu(module, abi)?;
        if backend == "verify" {
            let cres = codegen_module_cpu(module, abi)?;
            for (i, gm) in gres.metas.iter().enumerate() {
                let cm = cres.metas[i];
                let gb = &gres.code[gm.code_offset as usize..(gm.code_offset + gm.code_len) as usize];
                let cb = &cres.code[cm.code_offset as usize..(cm.code_offset + cm.code_len) as usize];
                if gm.status != 0 || gb != cb {
                    return Err(format!(
                        "GPU x86-64 mismatch on fn '{}' (status={}, gpu_len={}, cpu_len={})",
                        module.func_names[i],
                        gm.status,
                        gb.len(),
                        cb.len()
                    ));
                }
            }
        }
        gres
    } else {
        codegen_module_cpu(module, abi)?
    };
    let cg_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let label = match gpu {
        Some(ref g) => format!("GPU ({})", g.device_name),
        None => "CPU-oracle".to_string(),
    };
    Ok((res, label, cg_ms))
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("read_dir entry error: {e}"))?;
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

fn print_usage() {
    eprintln!("gpurustc v0.8.0 — GPU-Accelerated Rust Compiler");
    eprintln!("Usage:");
    eprintln!("  gpurustc compile <file.rs> -o <out.obj> [--emit coff|elf] [--backend auto|gpu|cpu|verify] [--no-opt]");
    eprintln!("  gpurustc run <file.rs> --fn <name> [--arg <i64> ...] [--backend auto|gpu|cpu|verify] [--no-opt]");
    eprintln!("  gpurustc bench-exec <file.rs> --fn <name> [--arg <i64> ...] [--iters 1000] [--backend auto|gpu|cpu|verify] [--no-opt]");
    eprintln!("  gpurustc bench [--funcs 10000] [--backend auto|gpu|cpu|verify] [--dump-src <path.rs>] [--no-opt]");
    eprintln!("  gpurustc corpus <dir> [--backend auto|gpu|cpu|verify]");
    eprintln!("  gpurustc mir-compile <file.mir> [--fn <name> --arg <i64> ...] [-o <out.obj>] [--emit coff|elf] [--backend auto|gpu|cpu|verify] [--no-opt]");
    eprintln!("  gpurustc doctor");
    eprintln!("  gpurustc cargo-stats <summary.ndjson>");
    eprintln!("  gpurustc wrap <rustc> <rustc-args...>   (or set RUSTC_WRAPPER=gpurustc)");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }

    // Auto-detect Cargo RUSTC_WRAPPER invocation: `gpurustc <path-to-rustc> <args...>`
    if wrapper::is_rustc_binary(&args[1]) {
        std::process::exit(wrapper::run_wrapper(&args[1], &args[2..]));
    }
    if args[1] == "wrap" {
        if args.len() < 3 {
            eprintln!("ERROR: missing <rustc> path for `wrap`");
            print_usage();
            std::process::exit(1);
        }
        std::process::exit(wrapper::run_wrapper(&args[2], &args[3..]));
    }

    let mut backend = "auto".to_string();
    for w in args.windows(2) {
        if w[0] == "--backend" {
            backend = w[1].clone();
        }
    }
    let optimize = !args.iter().any(|a| a == "--no-opt");

    match args[1].as_str() {
        "doctor" => {
            std::process::exit(doctor::run_doctor());
        }
        "cargo-stats" => {
            if args.len() < 3 {
                eprintln!("ERROR: missing NDJSON summary log path");
                print_usage();
                std::process::exit(1);
            }
            if let Err(e) = wrapper::print_summary_log_report(Path::new(&args[2])) {
                eprintln!("ERROR: {e}");
                std::process::exit(1);
            }
        }
        "compile" => {
            if args.len() < 3 {
                eprintln!("ERROR: missing input file");
                print_usage();
                std::process::exit(1);
            }
            let input = Path::new(&args[2]);
            let mut out_path = PathBuf::from("out.obj");
            let mut emit_fmt = "coff".to_string();
            for w in args.windows(2) {
                if w[0] == "-o" {
                    out_path = PathBuf::from(&w[1]);
                } else if w[0] == "--emit" {
                    emit_fmt = w[1].to_lowercase();
                }
            }
            let abi = match emit_fmt.as_str() {
                "coff" => TargetAbi::Win64,
                "elf" => TargetAbi::SysV,
                other => {
                    eprintln!("ERROR: unsupported --emit format '{other}' (expected 'coff' or 'elf')");
                    std::process::exit(1);
                }
            };
            let src = std::fs::read(input).expect("read input");
            let (res, label, lex_ms, parse_ms, cg_ms) = compile_bytes(&src, &backend, abi, optimize)
                .unwrap_or_else(|e| {
                    eprintln!("ERROR: {e}");
                    std::process::exit(1);
                });
            let obj = match emit_fmt.as_str() {
                "coff" => write_coff_x64(&res),
                "elf" => write_elf64_x86_64(&res),
                _ => unreachable!(),
            };
            std::fs::write(&out_path, &obj).expect("write obj");
            println!(
                "[gpurustc] {label} | emit={emit_fmt} | {} funcs -> {} ({} B .text, {} B obj) | lex={lex_ms:.2}ms parse={parse_ms:.2}ms codegen={cg_ms:.2}ms",
                res.func_names.len(),
                out_path.display(),
                res.code.len(),
                obj.len()
            );
        }
        "run" => {
            if args.len() < 3 {
                eprintln!("ERROR: missing input file");
                print_usage();
                std::process::exit(1);
            }
            let input = Path::new(&args[2]);
            let mut fn_name = "main".to_string();
            let mut fn_args: Vec<i64> = Vec::new();
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--fn" && i + 1 < args.len() {
                    fn_name = args[i + 1].clone();
                    i += 2;
                } else if args[i] == "--arg" && i + 1 < args.len() {
                    fn_args.push(args[i + 1].parse().expect("i64 arg"));
                    i += 2;
                } else if args[i] == "--backend" {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let src = std::fs::read(input).expect("read input");
            let (res, label, lex_ms, parse_ms, cg_ms) =
                compile_bytes(&src, &backend, TargetAbi::host_default(), optimize).unwrap_or_else(|e| {
                    eprintln!("ERROR: {e}");
                    std::process::exit(1);
                });
            #[cfg(windows)]
            {
                let val = gpurustc_codegen::jit_exec_i64(&res, &fn_name, &fn_args)
                    .unwrap_or_else(|e| {
                        eprintln!("JIT ERROR: {e}");
                        std::process::exit(1);
                    });
                println!("[gpurustc] {label} | lex={lex_ms:.2}ms parse={parse_ms:.2}ms codegen={cg_ms:.2}ms");
                println!("{fn_name}({fn_args:?}) = {val}");
            }
            #[cfg(not(windows))]
            {
                let _ = (res, label, lex_ms, parse_ms, cg_ms, fn_name, fn_args);
                eprintln!("ERROR: in-memory JIT execution is currently implemented on Windows x64");
                std::process::exit(1);
            }
        }
        "bench-exec" => {
            if args.len() < 3 {
                eprintln!("ERROR: missing input file");
                print_usage();
                std::process::exit(1);
            }
            let input = Path::new(&args[2]);
            let mut fn_name = "main".to_string();
            let mut fn_args: Vec<i64> = Vec::new();
            let mut iters: usize = 1000;
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--fn" && i + 1 < args.len() {
                    fn_name = args[i + 1].clone();
                    i += 2;
                } else if args[i] == "--arg" && i + 1 < args.len() {
                    fn_args.push(args[i + 1].parse().expect("i64 arg"));
                    i += 2;
                } else if args[i] == "--iters" && i + 1 < args.len() {
                    iters = args[i + 1].parse().expect("usize iters");
                    i += 2;
                } else if args[i] == "--backend" {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let src = std::fs::read(input).expect("read input");
            let (res, label, lex_ms, parse_ms, cg_ms) =
                compile_bytes(&src, &backend, TargetAbi::host_default(), optimize).unwrap_or_else(|e| {
                    eprintln!("ERROR: {e}");
                    std::process::exit(1);
                });
            let compile_ms = lex_ms + parse_ms + cg_ms;
            #[cfg(windows)]
            {
                let (val, exec_ms) = jit_bench_i64(&res, &fn_name, &fn_args, iters)
                    .unwrap_or_else(|e| {
                        eprintln!("JIT ERROR: {e}");
                        std::process::exit(1);
                    });
                let us_per_iter = (exec_ms * 1000.0) / (iters.max(1) as f64);
                println!(
                    "[gpurustc BENCH-EXEC] {label} | file={} | fn={fn_name}({fn_args:?}) | iters={iters}",
                    input.display()
                );
                println!(
                    "  compile={compile_ms:.3} ms (lex={lex_ms:.3} ms, parse={parse_ms:.3} ms, codegen={cg_ms:.3} ms) | code={} B",
                    res.code.len()
                );
                println!(
                    "  exec={exec_ms:.3} ms ({us_per_iter:.3} us/iter) | result={val}"
                );
            }
            #[cfg(not(windows))]
            {
                let _ = (res, label, compile_ms, fn_name, fn_args, iters);
                eprintln!("ERROR: bench-exec JIT is currently implemented on Windows x64");
                std::process::exit(1);
            }
        }
        "bench" => {
            let mut num_funcs = 5000usize;
            let mut dump_src: Option<PathBuf> = None;
            for w in args.windows(2) {
                if w[0] == "--funcs" {
                    num_funcs = w[1].parse().unwrap_or(5000);
                } else if w[0] == "--dump-src" {
                    dump_src = Some(PathBuf::from(&w[1]));
                }
            }
            let src = generate_bench_source(num_funcs);
            if let Some(ref p) = dump_src {
                std::fs::write(p, src.as_bytes()).expect("write --dump-src");
            }
            let lines = src.lines().count();
            let bytes = src.len();
            let mb = bytes as f64 / (1024.0 * 1024.0);
            let (res, label, lex_ms, parse_ms, cg_ms) =
                compile_bytes(src.as_bytes(), &backend, TargetAbi::host_default(), optimize)
                    .unwrap_or_else(|e| {
                        eprintln!("ERROR: {e}");
                        std::process::exit(1);
                    });
            let total_ms = lex_ms + parse_ms + cg_ms;
            let total_s = (total_ms / 1000.0).max(1e-9);
            let kloc_s = (lines as f64 / 1000.0) / total_s;
            let mb_s = mb / total_s;
            let lex_pct = if total_ms > 0.0 { lex_ms * 100.0 / total_ms } else { 0.0 };
            let parse_pct = if total_ms > 0.0 { parse_ms * 100.0 / total_ms } else { 0.0 };
            let cg_pct = if total_ms > 0.0 { cg_ms * 100.0 / total_ms } else { 0.0 };
            let cg_mb_s = if cg_ms > 0.0 {
                (res.code.len() as f64 / (1024.0 * 1024.0)) / (cg_ms / 1000.0)
            } else {
                0.0
            };

            println!(
                "[gpurustc BENCH] {label} | {num_funcs} funcs ({lines} LOC, {mb:.2} MB)"
            );
            println!(
                "  total={total_ms:.2} ms | throughput={kloc_s:.1} kLOC/s ({mb_s:.2} MB/s)"
            );
            println!(
                "  breakdown: lex={lex_ms:.2} ms ({lex_pct:.1}%) | parse={parse_ms:.2} ms ({parse_pct:.1}%) | x86-64 codegen={cg_ms:.2} ms ({cg_pct:.1}%, {cg_mb_s:.2} MB/s out)"
            );
            println!(
                "  emitted x86-64 machine code: {} bytes across {} functions",
                res.code.len(),
                res.metas.len()
            );
        }
        "corpus" => {
            if args.len() < 3 {
                eprintln!("ERROR: missing corpus directory");
                print_usage();
                std::process::exit(1);
            }
            let dir = Path::new(&args[2]);
            let mut rs_files = Vec::new();
            collect_rs_files(dir, &mut rs_files).unwrap_or_else(|e| {
                eprintln!("ERROR: {e}");
                std::process::exit(1);
            });
            rs_files.sort();
            if rs_files.is_empty() {
                eprintln!("ERROR: no .rs files found under {}", dir.display());
                std::process::exit(1);
            }

            let mut buf: Vec<u8> = Vec::new();
            let mut total_lines: usize = 0;
            for (idx, path) in rs_files.iter().enumerate() {
                let data = std::fs::read(path).unwrap_or_else(|e| {
                    eprintln!("ERROR: failed to read {}: {e}", path.display());
                    std::process::exit(1);
                });
                total_lines += data.iter().filter(|&&b| b == b'\n').count();
                if !data.is_empty() && *data.last().unwrap() != b'\n' {
                    total_lines += 1;
                }
                if idx > 0 {
                    buf.push(b'\n');
                }
                buf.extend_from_slice(&data);
            }

            let gpu = init_gpu_for_backend(&backend).unwrap_or_else(|e| {
                eprintln!("ERROR: {e}");
                std::process::exit(1);
            });

            let (total_tokens, fn_count, struct_count, impl_count, lex_ms, tok_ms, label) =
                if let Some(ref g) = gpu {
                    if backend == "verify" {
                        let t_lex = Instant::now();
                        let (states, gpu_stats) =
                            g.corpus_lex_and_count_gpu(&buf).unwrap_or_else(|e| {
                                eprintln!("ERROR: GPU DFA lex+stats failed: {e}");
                                std::process::exit(1);
                            });
                        let lex_ms = t_lex.elapsed().as_secs_f64() * 1000.0;

                        let cpu_states = dfa_monoid_scan_states(&buf);
                        if states != cpu_states {
                            let mismatch_pos = states
                                .iter()
                                .zip(cpu_states.iter())
                                .position(|(a, b)| a != b)
                                .unwrap_or(states.len().min(cpu_states.len()));
                            eprintln!(
                                "ERROR: GPU DFA states != CPU oracle at byte {mismatch_pos} (gpu={:?}, cpu={:?})",
                                states.get(mismatch_pos),
                                cpu_states.get(mismatch_pos)
                            );
                            std::process::exit(1);
                        }

                        let t_tok = Instant::now();
                        let cpu_stats = gpurustc_lexer::dfa_token_stats(&buf, &cpu_states);
                        let tok_ms = t_tok.elapsed().as_secs_f64() * 1000.0;
                        if gpu_stats != cpu_stats {
                            eprintln!(
                                "ERROR: GPU token stats {:?} != CPU DFA reference {:?}",
                                gpu_stats, cpu_stats
                            );
                            std::process::exit(1);
                        }

                        (
                            gpu_stats[0] as usize,
                            gpu_stats[1] as usize,
                            gpu_stats[2] as usize,
                            gpu_stats[3] as usize,
                            lex_ms,
                            tok_ms,
                            format!("GPU ({}) [VERIFIED byte-for-byte + stats vs CPU]", g.device_name),
                        )
                    } else {
                        // Fast path: 3-pass DFA + k_token_stats_gpu entirely in VRAM
                        // (zero per-byte states D2H, zero CPU token scan).
                        let t_gpu = Instant::now();
                        let stats = g.corpus_stats_only_gpu(&buf).unwrap_or_else(|e| {
                            eprintln!("ERROR: GPU corpus stats failed: {e}");
                            std::process::exit(1);
                        });
                        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                        (
                            stats[0] as usize,
                            stats[1] as usize,
                            stats[2] as usize,
                            stats[3] as usize,
                            gpu_ms,
                            0.0,
                            format!("GPU ({}) [VRAM stats, zero states D2H]", g.device_name),
                        )
                    }
                } else {
                    let t_lex = Instant::now();
                    let states = dfa_monoid_scan_states(&buf);
                    let lex_ms = t_lex.elapsed().as_secs_f64() * 1000.0;

                    let t_tok = Instant::now();
                    let toks = tokens_from_states(&buf, &states);
                    let tok_ms = t_tok.elapsed().as_secs_f64() * 1000.0;

                    let mut fn_count = 0usize;
                    let mut struct_count = 0usize;
                    let mut impl_count = 0usize;
                    for tok in &toks {
                        if tok.kind == TokenKind::KwFn as u16 {
                            fn_count += 1;
                        } else if tok.kind == TokenKind::KwStruct as u16 {
                            struct_count += 1;
                        } else if tok.kind == TokenKind::KwImpl as u16 {
                            impl_count += 1;
                        }
                    }
                    let total_tokens = toks.len().saturating_sub(1);
                    (
                        total_tokens,
                        fn_count,
                        struct_count,
                        impl_count,
                        lex_ms,
                        tok_ms,
                        "CPU-oracle".to_string(),
                    )
                };

            let total_bytes = buf.len();
            let mb = total_bytes as f64 / (1024.0 * 1024.0);
            let lex_s = (lex_ms / 1000.0).max(1e-9);
            let total_ms = lex_ms + tok_ms;
            let total_s = (total_ms / 1000.0).max(1e-9);
            let lex_mloc_s = (total_lines as f64 / 1_000_000.0) / lex_s;
            let lex_mb_s = mb / lex_s;
            let total_mloc_s = (total_lines as f64 / 1_000_000.0) / total_s;
            let total_mb_s = mb / total_s;

            println!("[gpurustc CORPUS] {label} | dir={}", dir.display());
            println!(
                "  files={} | lines={} | bytes={} ({mb:.2} MB) | tokens={total_tokens}",
                rs_files.len(),
                total_lines,
                total_bytes
            );
            println!(
                "  keywords: fn={fn_count} | struct={struct_count} | impl={impl_count}"
            );
            println!(
                "  timing: lex_ms={lex_ms:.2} ms | tok_ms={tok_ms:.2} ms | total={total_ms:.2} ms"
            );
            println!(
                "  throughput (lex):   {lex_mloc_s:.2} MLOC/s | {lex_mb_s:.2} MB/s"
            );
            println!(
                "  throughput (total): {total_mloc_s:.2} MLOC/s | {total_mb_s:.2} MB/s"
            );
        }
        "mir-compile" => {
            if args.len() < 3 {
                eprintln!("ERROR: missing input .mir file");
                print_usage();
                std::process::exit(1);
            }
            let input = Path::new(&args[2]);
            let mut fn_name: Option<String> = None;
            let mut fn_args: Vec<i64> = Vec::new();
            let mut out_path: Option<PathBuf> = None;
            let mut emit_fmt = "coff".to_string();
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--fn" && i + 1 < args.len() {
                    fn_name = Some(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--arg" && i + 1 < args.len() {
                    fn_args.push(args[i + 1].parse().expect("i64 arg"));
                    i += 2;
                } else if args[i] == "-o" && i + 1 < args.len() {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                } else if args[i] == "--emit" && i + 1 < args.len() {
                    emit_fmt = args[i + 1].to_lowercase();
                    i += 2;
                } else if args[i] == "--backend" {
                    i += 2;
                } else {
                    i += 1;
                }
            }

            let abi = if out_path.is_some() {
                match emit_fmt.as_str() {
                    "coff" => TargetAbi::Win64,
                    "elf" => TargetAbi::SysV,
                    other => {
                        eprintln!("ERROR: unsupported --emit format '{other}' (expected 'coff' or 'elf')");
                        std::process::exit(1);
                    }
                }
            } else {
                TargetAbi::host_default()
            };

            let mir_text = std::fs::read_to_string(input).unwrap_or_else(|e| {
                eprintln!("ERROR: failed to read {}: {e}", input.display());
                std::process::exit(1);
            });

            let t_parse = Instant::now();
            let mut module = mir_import::parse_rustc_mir(&mir_text).unwrap_or_else(|e| {
                eprintln!("MIR PARSE ERROR: {e}");
                std::process::exit(1);
            });
            if optimize {
                optimize_mir_module(&mut module);
            }
            let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

            let (res, label, cg_ms) = codegen_mir_module(&module, &backend, abi)
                .unwrap_or_else(|e| {
                    eprintln!("CODEGEN ERROR: {e}");
                    std::process::exit(1);
                });

            if let Some(ref out_p) = out_path {
                let obj = match emit_fmt.as_str() {
                    "coff" => write_coff_x64(&res),
                    "elf" => write_elf64_x86_64(&res),
                    _ => unreachable!(),
                };
                std::fs::write(out_p, &obj).expect("write obj");
                println!(
                    "[gpurustc MIR] {label} | emit={emit_fmt} | {} funcs -> {} ({} B .text, {} B obj) | mir_parse={parse_ms:.2}ms codegen={cg_ms:.2}ms",
                    res.func_names.len(),
                    out_p.display(),
                    res.code.len(),
                    obj.len()
                );
            }

            if let Some(ref target_fn) = fn_name {
                #[cfg(windows)]
                {
                    let val = gpurustc_codegen::jit_exec_i64(&res, target_fn, &fn_args)
                        .unwrap_or_else(|e| {
                            eprintln!("JIT ERROR: {e}");
                            std::process::exit(1);
                        });
                    if out_path.is_none() {
                        println!(
                            "[gpurustc MIR] {label} | {} funcs ({} B .text) | mir_parse={parse_ms:.2}ms codegen={cg_ms:.2}ms",
                            res.func_names.len(),
                            res.code.len()
                        );
                    }
                    println!("{target_fn}({fn_args:?}) = {val}");
                }
                #[cfg(not(windows))]
                {
                    let _ = (target_fn, fn_args);
                    eprintln!("ERROR: in-memory JIT execution is currently implemented on Windows x64");
                    std::process::exit(1);
                }
            } else if out_path.is_none() {
                println!(
                    "[gpurustc MIR] {label} | compiled {} funcs ({} B .text): {:?} | mir_parse={parse_ms:.2}ms codegen={cg_ms:.2}ms",
                    res.func_names.len(),
                    res.code.len(),
                    res.func_names
                );
            }
        }
        other => {
            eprintln!("Unknown command '{other}'");
            print_usage();
            std::process::exit(1);
        }
    }
}
