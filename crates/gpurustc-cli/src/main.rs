use std::path::{Path, PathBuf};
use std::time::Instant;
use gpurustc_codegen::{codegen_module_cpu, write_coff_x64, write_elf64_x86_64};
use gpurustc_cuda::GpuCompilerContext;
use gpurustc_frontend::Parser;
use gpurustc_ir::{CodegenResult, TargetAbi};
use gpurustc_lexer::{dfa_monoid_scan_states, tokens_from_states};

fn find_ptx() -> PathBuf {
    let candidates = [
        PathBuf::from("cuda/gpurustc_kernels.ptx"),
        PathBuf::from("gpurustc_kernels.ptx"),
    ];
    for c in candidates {
        if c.exists() {
            return c;
        }
    }
    PathBuf::from("cuda/gpurustc_kernels.ptx")
}

fn compile_bytes(
    src: &[u8],
    backend: &str,
    abi: TargetAbi,
) -> Result<(CodegenResult, String, f64, f64, f64), String> {
    let gpu = if backend == "cpu" {
        None
    } else {
        match GpuCompilerContext::try_new(&find_ptx()) {
            Ok(ctx) => Some(ctx),
            Err(e) if backend == "gpu" || backend == "verify" => {
                return Err(format!("GPU requested but unavailable: {e}"));
            }
            Err(_) => None,
        }
    };

    let t0 = Instant::now();
    let states = if let Some(ref g) = gpu {
        let gs = g.dfa_lex_gpu(src)?;
        if backend == "verify" {
            let cs = dfa_monoid_scan_states(src);
            if gs != cs {
                return Err("GPU DFA states != CPU oracle!".into());
            }
        }
        gs
    } else {
        dfa_monoid_scan_states(src)
    };
    let toks = tokens_from_states(src, &states);
    let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let module = Parser::new(src, &toks).parse_module()?;
    let parse_ms = t1.elapsed().as_secs_f64() * 1000.0;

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

fn print_usage() {
    eprintln!("gpurustc v0.1.0 — GPU-Accelerated Rust Compiler");
    eprintln!("Usage:");
    eprintln!("  gpurustc compile <file.rs> -o <out.obj> [--emit coff|elf] [--backend auto|gpu|cpu|verify]");
    eprintln!("  gpurustc run <file.rs> --fn <name> [--arg <i64> ...] [--backend auto|gpu|cpu|verify]");
    eprintln!("  gpurustc bench-exec <file.rs> --fn <name> [--arg <i64> ...] [--iters 1000] [--backend auto|gpu|cpu|verify]");
    eprintln!("  gpurustc bench [--funcs 10000] [--backend auto|gpu|cpu|verify] [--dump-src <path.rs>]");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }

    let mut backend = "auto".to_string();
    for w in args.windows(2) {
        if w[0] == "--backend" {
            backend = w[1].clone();
        }
    }

    match args[1].as_str() {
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
            let (res, label, lex_ms, parse_ms, cg_ms) = compile_bytes(&src, &backend, abi)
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
                compile_bytes(&src, &backend, TargetAbi::host_default()).unwrap_or_else(|e| {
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
                compile_bytes(&src, &backend, TargetAbi::host_default()).unwrap_or_else(|e| {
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
                compile_bytes(src.as_bytes(), &backend, TargetAbi::host_default())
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
        other => {
            eprintln!("Unknown command '{other}'");
            print_usage();
            std::process::exit(1);
        }
    }
}
