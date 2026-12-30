//! Self-diagnostic command (`gpurustc doctor`) for verifying toolchain,
//! CUDA driver / GPU availability, kernel binary presence, and end-to-end
//! `fib(20) == 6765` compilation + JIT execution parity.

use std::path::PathBuf;
use std::process::{Command, Stdio};

use gpurustc_codegen::{
    codegen_module_cpu, optimize_mir_module, write_coff_x64, write_elf64_x86_64,
};
use gpurustc_cuda::GpuCompilerPool;
use gpurustc_frontend::Parser;
use gpurustc_ir::TargetAbi;
use gpurustc_lexer::{dfa_monoid_scan_states, tokens_from_states};

const SELF_TEST_FIB_SRC: &str = r#"
pub fn fib(n: i64) -> i64 {
    let mut a = 0;
    let mut b = 1;
    let mut i = 0;
    while i < n {
        let next = a + b;
        a = b;
        b = next;
        i += 1;
    }
    return a;
}
"#;

fn probe_tool_version(bin: &str) -> String {
    match Command::new(bin)
        .arg("--version")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .unwrap_or("unknown")
            .trim()
            .to_string(),
        Ok(out) => format!("error (exit {:?})", out.status.code()),
        Err(_) => "not found in PATH".to_string(),
    }
}

fn find_kernel_binary_on_disk() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("GPURUSTC_KERNEL_PATH") {
        let p = PathBuf::from(env_path);
        if p.exists() {
            return Some(p);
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
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            for rel in &rel_candidates {
                let p = anc.join(rel);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Run the `gpurustc doctor` diagnostic suite and return a process exit code
/// (`0` on success, `1` if the live compiler self-test fails).
pub fn run_doctor() -> i32 {
    let version = env!("CARGO_PKG_VERSION");
    let abi = TargetAbi::host_default();
    let abi_label = match abi {
        TargetAbi::Win64 => "Win64 (COFF .obj)",
        TargetAbi::SysV => "SysV (ELF64 .o)",
    };

    println!("gpurustc doctor (v{version})");
    println!("========================================");
    println!(
        "Host:          {}-{} | ABI: {abi_label}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("rustc:         {}", probe_tool_version("rustc"));
    println!("cargo:         {}", probe_tool_version("cargo"));

    let kernel_path = find_kernel_binary_on_disk();
    match &kernel_path {
        Some(path) => {
            let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let kind = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_uppercase())
                .unwrap_or_else(|| "BIN".to_string());
            println!("Kernel binary: [OK] {} ({kind}, {size} B)", path.display());
        }
        None => {
            println!(
                "Kernel binary: [MISSING] gpurustc_kernels.fatbin / .ptx not found (set GPURUSTC_KERNEL_PATH)"
            );
        }
    }

    let driver_lib = if cfg!(windows) {
        "nvcuda.dll"
    } else {
        "libcuda.so.1"
    };

    let gpu_spec = std::env::var("GPURUSTC_GPUS")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "all".to_string());

    let gpu_pool = match &kernel_path {
        Some(path) => match GpuCompilerPool::try_new(path, &gpu_spec) {
            Ok(pool) => {
                let gpu_list = pool
                    .contexts()
                    .iter()
                    .map(|c| format!("GPU {}", c.device_index))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!(
                    "CUDA / GPU:    [OK] {} ({gpu_list}) (CUDA Driver API ready via {driver_lib})",
                    pool.label()
                );
                Some(pool)
            }
            Err(reason) => {
                println!(
                    "CUDA / GPU:    [FALLBACK] CPU backend active ({reason}; expected {driver_lib})"
                );
                None
            }
        },
        None => {
            println!(
                "CUDA / GPU:    [FALLBACK] CPU backend active (kernel binary not found on disk; driver={driver_lib})"
            );
            None
        }
    };

    println!("----------------------------------------");
    println!("Live Self-Test: fib(20) == 6765");

    let mut failed = false;
    let src = SELF_TEST_FIB_SRC.as_bytes();
    let states = dfa_monoid_scan_states(src);
    let toks = tokens_from_states(src, &states);

    let mut module = match Parser::new(src, &toks).parse_module() {
        Ok(m) => m,
        Err(e) => {
            println!("  [FAIL] Frontend parse error: {e}");
            return 1;
        }
    };
    optimize_mir_module(&mut module);

    let cpu_res = match codegen_module_cpu(&module, abi) {
        Ok(r) => {
            println!(
                "  [OK]   CPU x86-64 codegen: {} B emitted",
                r.code.len()
            );
            r
        }
        Err(e) => {
            println!("  [FAIL] CPU x86-64 codegen failed: {e}");
            return 1;
        }
    };

    match abi {
        TargetAbi::Win64 => {
            let coff = write_coff_x64(&cpu_res);
            if coff.len() >= 2 && coff[0..2] == 0x8664u16.to_le_bytes() {
                println!(
                    "  [OK]   COFF .obj emit: {} B (x86-64 machine 0x8664)",
                    coff.len()
                );
            } else {
                println!("  [FAIL] COFF .obj emit: invalid x86-64 COFF header");
                failed = true;
            }
        }
        TargetAbi::SysV => {
            let elf = write_elf64_x86_64(&cpu_res);
            let valid_elf64 = elf.len() >= 64
                && &elf[0..4] == b"\x7fELF"
                && elf[4] == 2
                && elf[18..20] == 0x003Eu16.to_le_bytes();
            if valid_elf64 {
                println!(
                    "  [OK]   ELF64 .o emit:  {} B (x86-64 ET_REL, valid ELF64 header)",
                    elf.len()
                );
            } else {
                println!("  [FAIL] ELF64 .o emit: invalid x86-64 ELF64 header");
                failed = true;
            }
        }
    }

    if let Some(ref pool) = gpu_pool {
        for gpu in pool.contexts() {
            match gpu.codegen_module_gpu(&module, abi) {
                Ok(gpu_res) => {
                    let mut parity_ok = gpu_res.metas.len() == cpu_res.metas.len();
                    if parity_ok {
                        for (gm, cm) in gpu_res.metas.iter().zip(cpu_res.metas.iter()) {
                            let gb = &gpu_res.code
                                [gm.code_offset as usize..(gm.code_offset + gm.code_len) as usize];
                            let cb = &cpu_res.code
                                [cm.code_offset as usize..(cm.code_offset + cm.code_len) as usize];
                            if gm.status != 0 || gb != cb {
                                parity_ok = false;
                                break;
                            }
                        }
                    }
                    if parity_ok {
                        println!(
                            "  [OK]   GPU {} ({}) x86-64 codegen: bit-exact parity with CPU ({} B)",
                            gpu.device_index,
                            gpu.device_name,
                            gpu_res.code.len()
                        );
                    } else {
                        println!(
                            "  [FAIL] GPU {} ({}) x86-64 output diverged from CPU oracle",
                            gpu.device_index, gpu.device_name
                        );
                        failed = true;
                    }
                }
                Err(e) => {
                    println!(
                        "  [FAIL] GPU {} ({}) x86-64 codegen failed: {e}",
                        gpu.device_index, gpu.device_name
                    );
                    failed = true;
                }
            }
        }
    }

    #[cfg(windows)]
    {
        match gpurustc_codegen::jit_exec_i64(&cpu_res, "fib", &[20]) {
            Ok(6765) => {
                println!("  [OK]   Win64 JIT exec: fib(20) == 6765");
            }
            Ok(other) => {
                println!("  [FAIL] Win64 JIT exec: expected fib(20) == 6765, got {other}");
                failed = true;
            }
            Err(e) => {
                println!("  [FAIL] Win64 JIT exec error: {e}");
                failed = true;
            }
        }
    }

    #[cfg(not(windows))]
    {
        println!("  [SKIP] In-memory JIT exec is Windows x64 only (SysV ELF64 .o codegen verified)");
    }

    let exe_str = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| {
            if cfg!(windows) {
                "gpurustc.exe".to_string()
            } else {
                "gpurustc".to_string()
            }
        });

    println!("----------------------------------------");
    println!("Quick-Start RUSTC_WRAPPER Snippets:");
    println!("  PowerShell:");
    println!("    $env:RUSTC_WRAPPER = \"{exe_str}\"");
    println!("    $env:GPURUSTC_MIR_OFFLOAD = \"1\"");
    println!("    cargo build");
    println!("  Bash / Zsh:");
    println!("    export RUSTC_WRAPPER=\"{exe_str}\"");
    println!("    export GPURUSTC_MIR_OFFLOAD=1");
    println!("    cargo build");

    if failed { 1 } else { 0 }
}
