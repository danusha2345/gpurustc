use std::path::{Path, PathBuf};
use std::time::Instant;
use gpurustc_codegen::{codegen_module_cpu, write_coff_x64};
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
        if c.exists() { return c; }
    }
    PathBuf::from("cuda/gpurustc_kernels.ptx")
}

fn compile_bytes(src: &[u8], backend: &str, abi: TargetAbi) -> Result<(CodegenResult, String, f64, f64, f64), String> {
    let gpu = if backend == "cpu" {
        None
    } else {
        match GpuCompilerContext::try_new(&find_ptx()) {
            Ok(ctx) => Some(ctx),
            Err(e) if backend == "gpu" || backend == "verify" => return Err(format!("GPU requested but unavailable: {e}")),
            Err(_) => None,
        }
    };

    let t0 = Instant::now();
    let states = if let Some(ref g) = gpu {
        let gs = g.dfa_lex_gpu(src)?;
        if backend == "verify" {
            let cs = dfa_monoid_scan_states(src);
            if gs != cs { return Err("GPU DFA states != CPU oracle!".into()); }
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
                    return Err(format!("GPU x86-64 mismatch on fn '{}' (status={}, gpu_len={}, cpu_len={})",
                        module.func_names[i], gm.status, gb.len(), cb.len()));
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
    let mut s = String::with_capacity(num_funcs * 180);
    for i in 0..num_funcs {
        let k = (i % 97) + 3;
        s.push_str(&format!(
            "pub fn f_{i}(a: i64, b: i64) -> i64 {{\n    let mut acc = a + {k};\n    let mut i = 0;\n    while i < 4 {{\n        acc += (b ^ i) + a;\n        i += 1;\n    }}\n    return acc;\n}}\n"
        ));
    }
    s
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("gpurustc v0.1.0 — GPU-Accelerated Rust Compiler");
        eprintln!("Usage:");
        eprintln!("  gpurustc compile <file.rs> -o <out.obj> [--backend auto|gpu|cpu|verify]");
        eprintln!("  gpurustc run <file.rs> --fn <name> [--arg <i64> ...] [--backend auto|gpu|cpu|verify]");
        eprintln!("  gpurustc bench [--funcs 10000] [--backend auto|gpu|cpu|verify]");
        std::process::exit(1);
    }

    let mut backend = "auto".to_string();
    for w in args.windows(2) {
        if w[0] == "--backend" { backend = w[1].clone(); }
    }

    match args[1].as_str() {
        "compile" => {
            let input = Path::new(&args[2]);
            let mut out_path = PathBuf::from("out.obj");
            for w in args.windows(2) {
                if w[0] == "-o" { out_path = PathBuf::from(&w[1]); }
            }
            let src = std::fs::read(input).expect("read input");
            let (res, label, lex_ms, parse_ms, cg_ms) = compile_bytes(&src, &backend, TargetAbi::host_default())
                .unwrap_or_else(|e| { eprintln!("ERROR: {e}"); std::process::exit(1); });
            let obj = write_coff_x64(&res);
            std::fs::write(&out_path, &obj).expect("write obj");
            println!("[gpurustc] {label} | {} funcs -> {} ({} B .text, {} B .obj) | lex={lex_ms:.2}ms parse={parse_ms:.2}ms codegen={cg_ms:.2}ms",
                res.func_names.len(), out_path.display(), res.code.len(), obj.len());
        }
        "run" => {
            let input = Path::new(&args[2]);
            let mut fn_name = "main".to_string();
            let mut fn_args: Vec<i64> = Vec::new();
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--fn" && i + 1 < args.len() { fn_name = args[i + 1].clone(); i += 2; }
                else if args[i] == "--arg" && i + 1 < args.len() { fn_args.push(args[i + 1].parse().expect("i64 arg")); i += 2; }
                else if args[i] == "--backend" { i += 2; }
                else { i += 1; }
            }
            let src = std::fs::read(input).expect("read input");
            let (res, label, lex_ms, parse_ms, cg_ms) = compile_bytes(&src, &backend, TargetAbi::host_default())
                .unwrap_or_else(|e| { eprintln!("ERROR: {e}"); std::process::exit(1); });
            #[cfg(windows)]
            {
                let val = gpurustc_codegen::jit_exec_i64(&res, &fn_name, &fn_args)
                    .unwrap_or_else(|e| { eprintln!("JIT ERROR: {e}"); std::process::exit(1); });
                println!("[gpurustc] {label} | lex={lex_ms:.2}ms parse={parse_ms:.2}ms codegen={cg_ms:.2}ms");
                println!("{fn_name}({fn_args:?}) = {val}");
            }
        }
        "bench" => {
            let mut num_funcs = 5000usize;
            for w in args.windows(2) {
                if w[0] == "--funcs" { num_funcs = w[1].parse().unwrap_or(5000); }
            }
            let src = generate_bench_source(num_funcs);
            let lines = src.lines().count();
            let (res, label, lex_ms, parse_ms, cg_ms) = compile_bytes(src.as_bytes(), &backend, TargetAbi::host_default())
                .unwrap_or_else(|e| { eprintln!("ERROR: {e}"); std::process::exit(1); });
            let total_ms = lex_ms + parse_ms + cg_ms;
            let kloc_s = (lines as f64 / 1000.0) / (total_ms / 1000.0);
            println!("[gpurustc BENCH] {label} | {num_funcs} funcs ({lines} LOC, {} KB)", src.len() / 1024);
            println!("  lex={lex_ms:.2} ms | parse={parse_ms:.2} ms | x86-64 codegen={cg_ms:.2} ms | total={total_ms:.2} ms ({kloc_s:.1} kLOC/s)");
            println!("  emitted x86-64 machine code: {} bytes across {} functions", res.code.len(), res.metas.len());
        }
        other => {
            eprintln!("Unknown command '{other}'");
            std::process::exit(1);
        }
    }
}
