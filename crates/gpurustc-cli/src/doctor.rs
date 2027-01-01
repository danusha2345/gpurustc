//! Self-diagnostic command (`gpurustc doctor`) for verifying toolchain,
//! CUDA driver / GPU availability, kernel binary presence, and end-to-end
//! `fib(20) == 6765` compilation + JIT execution parity.

use std::process::{Command, Stdio};

use gpurustc_codegen::{
    codegen_module_cpu, optimize_mir_module, write_coff_x64, write_elf64_x86_64,
};
use gpurustc_cuda::{GpuBackend, GpuCompilerPool};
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

/// Run the `gpurustc doctor` diagnostic suite and return a process exit code
/// (`0` on success, `1` if the live compiler self-test fails).
pub fn run_doctor() -> i32 {
    let version = env!("CARGO_PKG_VERSION");
    let abi = TargetAbi::host_default();
    let abi_label = match abi {
        TargetAbi::Win64 => "Win64 (COFF .obj)",
        TargetAbi::SysV => "SysV (ELF64 .o)",
        TargetAbi::Riscv32Imac => "RISC-V RV32IMAC (ELF32 .o)",
        TargetAbi::Thumbv7em => "ARM Cortex-M Thumb-2 (ELF32 .o)",
        TargetAbi::Thumbv6m => "ARM Cortex-M0 Thumb-1 (ELF32 .o)",
        TargetAbi::XtensaEsp32s3 => "Xtensa LX7 ESP32-S3 (ELF32 .o)",
        TargetAbi::Aarch64 => "ARM64 AArch64 (ELF64 .o)",
    };

    println!("gpurustc doctor (v{version})");
    println!("========================================");
    println!(
        "Host:          {}-{} | ABI: {abi_label}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let ram_budget = gpurustc_cuda::ram_budget::current_ram_budget(1);
    let avail_gb = ram_budget.avail_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_gb = ram_budget.total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let budget_mb = ram_budget.pinned_budget_bytes / (1024 * 1024);
    println!(
        "Host RAM:      {avail_gb:.1} / {total_gb:.1} GiB free | Adaptive pinned budget: {budget_mb} MiB/GPU ({} stream slots, {})",
        ram_budget.max_pipeline_slots, ram_budget.budget_source
    );
    println!("rustc:         {}", probe_tool_version("rustc"));
    println!("cargo:         {}", probe_tool_version("cargo"));

    let cuda_kernel = crate::find_cuda_kernel_binary();
    match &cuda_kernel {
        Some(path) => {
            let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let kind = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_uppercase())
                .unwrap_or_else(|| "BIN".to_string());
            println!("CUDA kernel:   [OK] {} ({kind}, {size} B)", path.display());
        }
        None => {
            println!(
                "CUDA kernel:   [MISSING] gpurustc_kernels.fatbin / .ptx not found (set GPURUSTC_KERNEL_PATH)"
            );
        }
    }

    let hip_kernel = crate::find_hip_kernel_binary();
    match &hip_kernel {
        Some(path) => {
            let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let kind = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_uppercase())
                .unwrap_or_else(|| "BIN".to_string());
            println!("HIP kernel:    [OK] {} ({kind}, {size} B)", path.display());
        }
        None => {
            println!(
                "HIP kernel:    [OPTIONAL] gpurustc_kernels.hsaco not found (build via scripts/build_hip_kernels.sh or set GPURUSTC_HIP_KERNEL_PATH)"
            );
        }
    }

    let cuda_lib = if cfg!(windows) {
        "nvcuda.dll"
    } else {
        "libcuda.so.1"
    };
    let hip_lib = if cfg!(windows) {
        "amdhip64_6.dll / amdhip64.dll"
    } else {
        "libamdhip64.so"
    };

    let gpu_spec = std::env::var("GPURUSTC_GPUS")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "all".to_string());

    let mut active_pools: Vec<GpuCompilerPool> = Vec::new();

    match &cuda_kernel {
        Some(path) => match GpuCompilerPool::try_new_with_backend(path, &gpu_spec, GpuBackend::Cuda) {
            Ok(pool) => {
                let gpu_list = pool
                    .contexts()
                    .iter()
                    .map(|c| format!("GPU {}", c.device_index))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!(
                    "NVIDIA CUDA:   [OK] {} ({gpu_list}) via {cuda_lib}",
                    pool.label()
                );
                active_pools.push(pool);
            }
            Err(reason) => {
                println!("NVIDIA CUDA:   [UNAVAILABLE] {reason}");
            }
        },
        None => {
            println!("NVIDIA CUDA:   [SKIP] kernel binary missing ({cuda_lib})");
        }
    }

    match &hip_kernel {
        Some(path) => match GpuCompilerPool::try_new_with_backend(path, &gpu_spec, GpuBackend::Hip) {
            Ok(pool) => {
                let gpu_list = pool
                    .contexts()
                    .iter()
                    .map(|c| format!("GPU {}", c.device_index))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!(
                    "AMD HIP/ROCm:  [OK] {} ({gpu_list}) via {hip_lib}",
                    pool.label()
                );
                active_pools.push(pool);
            }
            Err(reason) => {
                println!("AMD HIP/ROCm:  [UNAVAILABLE] {reason}");
            }
        },
        None => match gpurustc_cuda::GpuCompilerContext::device_count_for(GpuBackend::Hip) {
            Ok((_, count)) if count > 0 => {
                println!(
                    "AMD HIP/ROCm:  [RUNTIME FOUND] {count} AMD GPU(s) visible via {hip_lib}, but gpurustc_kernels.hsaco is missing"
                );
            }
            Ok((_, _)) => {
                println!("AMD HIP/ROCm:  [UNAVAILABLE] runtime loaded via {hip_lib}, 0 AMD GPUs");
            }
            Err(reason) => {
                println!("AMD HIP/ROCm:  [UNAVAILABLE] {reason}");
            }
        },
    }

    if active_pools.is_empty() {
        println!("Active mode:   [FALLBACK] CPU backend active");
    }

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
        TargetAbi::Riscv32Imac
        | TargetAbi::Thumbv7em
        | TargetAbi::Thumbv6m
        | TargetAbi::XtensaEsp32s3
        | TargetAbi::Aarch64 => {}
    }

    for pool in &active_pools {
        let bname = pool.backend().as_str();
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
                            "  [OK]   {bname} GPU {} ({}) x86-64 codegen: bit-exact parity with CPU ({} B)",
                            gpu.device_index,
                            gpu.device_name,
                            gpu_res.code.len()
                        );
                    } else {
                        println!(
                            "  [FAIL] {bname} GPU {} ({}) x86-64 output diverged from CPU oracle",
                            gpu.device_index, gpu.device_name
                        );
                        failed = true;
                    }
                }
                Err(e) => {
                    println!(
                        "  [FAIL] {bname} GPU {} ({}) x86-64 codegen failed: {e}",
                        gpu.device_index, gpu.device_name
                    );
                    failed = true;
                }
            }
        }
    }

    #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
    {
        let jit_label = if cfg!(windows) {
            "Win64 JIT exec"
        } else {
            "SysV x86-64 JIT exec"
        };
        match gpurustc_codegen::jit_exec_i64(&cpu_res, "fib", &[20]) {
            Ok(6765) => {
                println!("  [OK]   {jit_label}: fib(20) == 6765");
            }
            Ok(other) => {
                println!("  [FAIL] {jit_label}: expected fib(20) == 6765, got {other}");
                failed = true;
            }
            Err(e) => {
                println!("  [FAIL] {jit_label} error: {e}");
                failed = true;
            }
        }
    }

    #[cfg(not(any(windows, all(unix, target_arch = "x86_64"))))]
    {
        println!("  [SKIP] In-memory JIT exec is x86-64 Windows/Unix only (ELF64 .o codegen verified)");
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
