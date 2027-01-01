mod daemon;
mod doctor;
mod mir_import;
mod wrapper;

use std::path::{Path, PathBuf};
use std::time::Instant;
use gpurustc_codegen::{
    codegen_module_cpu, optimize_mir_module_for_abi, write_object_file,
};
use gpurustc_cuda::{ActiveGpuBackend, GpuBackend, GpuCompilerPool};
use gpurustc_frontend::Parser;
use gpurustc_ir::{CodegenResult, MirModule, OptLevel, TargetAbi};
use gpurustc_lexer::{dfa_monoid_scan_states, tokens_from_states};

pub(crate) fn find_cuda_kernel_binary() -> Option<PathBuf> {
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

pub(crate) fn find_hip_kernel_binary() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("GPURUSTC_HIP_KERNEL_PATH") {
        let p = PathBuf::from(env_path);
        if p.exists() {
            return Some(p);
        }
    }
    let rel_candidates = [
        "cuda/gpurustc_kernels.hsaco",
        "gpurustc_kernels.hsaco",
        "hip/gpurustc_kernels.hsaco",
        "cuda/gpurustc_kernels.co",
        "gpurustc_kernels.co",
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

pub(crate) fn format_gpu_label(pool: &GpuCompilerPool) -> String {
    match pool.backend() {
        ActiveGpuBackend::Cuda => format!("GPU ({})", pool.label()),
        ActiveGpuBackend::Hip => format!("GPU [AMD HIP] ({})", pool.label()),
    }
}

pub(crate) fn resolve_requested_gpu_backend(backend: &str, gpu_backend_override: &str) -> Result<Option<GpuBackend>, String> {
    match backend.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok(None),
        "cuda" | "nvidia" => Ok(Some(GpuBackend::Cuda)),
        "hip" | "amd" | "rocm" => Ok(Some(GpuBackend::Hip)),
        "auto" | "gpu" | "verify" => Ok(Some(GpuBackend::parse(gpu_backend_override)?)),
        other => Err(format!(
            "unsupported --backend {other:?} (expected auto, gpu, cuda, hip, amd, rocm, cpu, or verify)"
        )),
    }
}

pub(crate) fn is_forced_gpu_backend(backend: &str) -> bool {
    matches!(
        backend.trim().to_ascii_lowercase().as_str(),
        "gpu" | "cuda" | "nvidia" | "hip" | "amd" | "rocm" | "verify"
    )
}

pub(crate) fn init_gpu_for_backend(
    backend: &str,
    gpu_spec: &str,
    gpu_backend_override: &str,
) -> Result<Option<GpuCompilerPool>, String> {
    let Some(pref) = resolve_requested_gpu_backend(backend, gpu_backend_override)? else {
        return Ok(None);
    };
    let cuda_bin = find_cuda_kernel_binary();
    let hip_bin = find_hip_kernel_binary();
    match GpuCompilerPool::try_new_auto(cuda_bin.as_deref(), hip_bin.as_deref(), gpu_spec, pref) {
        Ok(pool) => Ok(Some(pool)),
        Err(e) if is_forced_gpu_backend(backend) => {
            Err(format!("GPU requested but unavailable: {e}"))
        }
        Err(_) => Ok(None),
    }
}

fn mcu_bytes_match_modulo_calls(
    abi: TargetAbi,
    g_base: u32,
    c_base: u32,
    gb: &[u8],
    cb: &[u8],
    g_off_to_fn: &std::collections::HashMap<u32, usize>,
    c_off_to_fn: &std::collections::HashMap<u32, usize>,
) -> bool {
    if gb.len() != cb.len() {
        return false;
    }
    let sext = |val: u32, bits: u32| -> i32 {
        let sh = 32 - bits;
        ((val << sh) as i32) >> sh
    };
    let mut pc = 0usize;
    while pc + 2 <= gb.len() {
        if abi.is_xtensa() {
            if pc == 3 && gb.len() >= 8 && (gb[3] & 0x3F) == 0x06 && (cb[3] & 0x3F) == 0x06 {
                let gw = (gb[3] as u32) | ((gb[4] as u32) << 8) | ((gb[5] as u32) << 16);
                let cw = (cb[3] as u32) | ((cb[4] as u32) << 8) | ((cb[5] as u32) << 16);
                if gw != cw {
                    return false;
                }
                let rel = sext(gw >> 6, 18);
                let next = (pc as i32 + 4 + rel) as usize;
                if next > pc && next <= gb.len() {
                    if gb[pc..next] != cb[pc..next] {
                        return false;
                    }
                    pc = next;
                    continue;
                }
            }
            if (gb[pc] & 0x08) != 0 || (cb[pc] & 0x08) != 0 {
                if gb[pc..pc + 2] != cb[pc..pc + 2] {
                    return false;
                }
                pc += 2;
                continue;
            }
            if pc + 3 > gb.len() {
                return gb[pc..] == cb[pc..];
            }
            let gi = (gb[pc] as u32) | ((gb[pc + 1] as u32) << 8) | ((gb[pc + 2] as u32) << 16);
            let ci = (cb[pc] as u32) | ((cb[pc + 1] as u32) << 8) | ((cb[pc + 2] as u32) << 16);
            if gi != ci {
                if (gi & 0x3F) != 0x25 || (ci & 0x3F) != 0x25 {
                    return false;
                }
                let dec = |insn: u32, base: u32| -> u32 {
                    let off18 = sext(insn >> 6, 18);
                    let call_base = (base.wrapping_add(pc as u32).wrapping_add(3)) & !3;
                    call_base.wrapping_add((off18 << 2) as u32)
                };
                let gt = g_off_to_fn.get(&dec(gi, g_base));
                let ct = c_off_to_fn.get(&dec(ci, c_base));
                if gt.is_none() || gt != ct {
                    return false;
                }
            }
            pc += 3;
        } else if abi.is_riscv32() {
            let gh = u16::from_le_bytes([gb[pc], gb[pc + 1]]);
            let ch = u16::from_le_bytes([cb[pc], cb[pc + 1]]);
            if (gh & 3) != 3 || (ch & 3) != 3 {
                if gh != ch {
                    return false;
                }
                pc += 2;
                continue;
            }
            if pc + 4 > gb.len() {
                return gb[pc..] == cb[pc..];
            }
            let gi = u32::from_le_bytes([gb[pc], gb[pc + 1], gb[pc + 2], gb[pc + 3]]);
            let ci = u32::from_le_bytes([cb[pc], cb[pc + 1], cb[pc + 2], cb[pc + 3]]);
            if gi != ci {
                if (gi & 0xFFF) != 0x0EF || (ci & 0xFFF) != 0x0EF {
                    return false;
                }
                let dec = |insn: u32, base: u32| -> u32 {
                    let imm21 = (((insn >> 31) & 1) << 20)
                        | (((insn >> 12) & 0xFF) << 12)
                        | (((insn >> 20) & 1) << 11)
                        | (((insn >> 21) & 0x3FF) << 1);
                    base.wrapping_add(pc as u32).wrapping_add(sext(imm21, 21) as u32)
                };
                let gt = g_off_to_fn.get(&dec(gi, g_base));
                let ct = c_off_to_fn.get(&dec(ci, c_base));
                if gt.is_none() || gt != ct {
                    return false;
                }
            }
            pc += 4;
        } else {
            let g1 = u16::from_le_bytes([gb[pc], gb[pc + 1]]);
            let c1 = u16::from_le_bytes([cb[pc], cb[pc + 1]]);
            let g_t32 = matches!(g1 >> 11, 0b11101 | 0b11110 | 0b11111);
            let c_t32 = matches!(c1 >> 11, 0b11101 | 0b11110 | 0b11111);
            if !g_t32 || !c_t32 {
                if g1 != c1 {
                    return false;
                }
                pc += 2;
                continue;
            }
            if pc + 4 > gb.len() {
                return gb[pc..] == cb[pc..];
            }
            let g2 = u16::from_le_bytes([gb[pc + 2], gb[pc + 3]]);
            let c2 = u16::from_le_bytes([cb[pc + 2], cb[pc + 3]]);
            if g1 != c1 || g2 != c2 {
                let is_bl = |h1: u16, h2: u16| (h1 & 0xF800) == 0xF000 && (h2 & 0xD000) == 0xD000;
                if !is_bl(g1, g2) || !is_bl(c1, c2) {
                    return false;
                }
                let dec = |h1: u16, h2: u16, base: u32| -> u32 {
                    let s = ((h1 >> 10) & 1) as u32;
                    let j1 = ((h2 >> 13) & 1) as u32;
                    let j2 = ((h2 >> 11) & 1) as u32;
                    let i1 = (!(j1 ^ s)) & 1;
                    let i2 = (!(j2 ^ s)) & 1;
                    let raw = (s << 24)
                        | (i1 << 23)
                        | (i2 << 22)
                        | (((h1 & 0x3FF) as u32) << 12)
                        | (((h2 & 0x7FF) as u32) << 1);
                    base.wrapping_add(pc as u32).wrapping_add(4).wrapping_add(sext(raw, 25) as u32)
                };
                let gt = g_off_to_fn.get(&dec(g1, g2, g_base));
                let ct = c_off_to_fn.get(&dec(c1, c2, c_base));
                if gt.is_none() || gt != ct {
                    return false;
                }
            }
            pc += 4;
        }
    }
    gb[pc..] == cb[pc..]
}

pub(crate) fn verify_gpu_vs_cpu_codegen(
    module: &MirModule,
    gres: &CodegenResult,
    abi: TargetAbi,
) -> Result<(), String> {
    let cres = codegen_module_cpu(module, abi)?;
    if gres.metas.len() != cres.metas.len() {
        return Err(format!(
            "GPU x86-64 meta count mismatch (gpu={}, cpu={})",
            gres.metas.len(),
            cres.metas.len()
        ));
    }
    let is_mcu = abi.is_mcu();
    let (g_off_to_fn, c_off_to_fn) = if is_mcu {
        let mut gm_map = std::collections::HashMap::with_capacity(gres.metas.len());
        let mut cm_map = std::collections::HashMap::with_capacity(cres.metas.len());
        for (idx, m) in gres.metas.iter().enumerate() {
            if m.status == 0 {
                gm_map.insert(m.code_offset, idx);
            }
        }
        for (idx, m) in cres.metas.iter().enumerate() {
            if m.status == 0 {
                cm_map.insert(m.code_offset, idx);
            }
        }
        (gm_map, cm_map)
    } else {
        (std::collections::HashMap::new(), std::collections::HashMap::new())
    };
    for (i, gm) in gres.metas.iter().enumerate() {
        let cm = cres.metas[i];
        let gb = &gres.code[gm.code_offset as usize..(gm.code_offset + gm.code_len) as usize];
        let cb = &cres.code[cm.code_offset as usize..(cm.code_offset + cm.code_len) as usize];
        let bytes_ok = if gb == cb {
            true
        } else if is_mcu {
            mcu_bytes_match_modulo_calls(
                abi,
                gm.code_offset,
                cm.code_offset,
                gb,
                cb,
                &g_off_to_fn,
                &c_off_to_fn,
            )
        } else {
            false
        };
        if gm.status != 0 || !bytes_ok {
            return Err(format!(
                "GPU x86-64 mismatch on fn '{}' (status={}, gpu_len={}, cpu_len={})",
                module.func_names[i],
                gm.status,
                gb.len(),
                cb.len()
            ));
        }
    }
    Ok(())
}

fn compile_bytes_with_pool(
    src: &[u8],
    backend: &str,
    pool: Option<&GpuCompilerPool>,
    abi: TargetAbi,
    opt_level: OptLevel,
) -> Result<(CodegenResult, String, f64, f64, f64), String> {
    // Fast path: 100% VRAM-resident GPU E2E pipeline (DFA + brace spans + k_parse_fns_gpu + k_mir_to_*)
    // with zero MIR host roundtrip. Automatically falls back if any function uses unsupported syntax
    // or when opt_level == O0 or abi requires CPU-side patching.
    if backend != "verify" && opt_level != OptLevel::O0 {
        if let Some(p) = pool {
            if let Ok(Some((res, lex_ms, parse_ms, cg_ms))) =
                p.compile_source_multi_gpu_e2e(src, abi)
            {
                let label = format!("{} [100% VRAM E2E]", format_gpu_label(p));
                return Ok((res, label, lex_ms, parse_ms, cg_ms));
            }
        }
    }

    let (mut module, lex_ms, parse_ms) = if let Some(p) = pool {
        let primary = p.primary();
        if backend != "verify" {
            // Fast GPU path: 3-pass DFA + 3-pass brace-depth fn-span finder in VRAM (zero states D2H)
            // followed by parallel per-function slice parsing (zero global Vec<Token>).
            let t0 = Instant::now();
            if let Ok(spans) = primary.find_fn_spans_gpu(src) {
                if !spans.is_empty() {
                    let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let t1 = Instant::now();
                    let mut module = gpurustc_frontend::parse_source_from_fn_spans(src, &spans)?;
                    optimize_mir_module_for_abi(&mut module, opt_level, abi);
                    let parse_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    (module, lex_ms, parse_ms)
                } else {
                    let states = primary.dfa_lex_gpu(src)?;
                    let toks = tokens_from_states(src, &states);
                    let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let t1 = Instant::now();
                    let mut module = Parser::new(src, &toks).parse_module()?;
                    optimize_mir_module_for_abi(&mut module, opt_level, abi);
                    let parse_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    (module, lex_ms, parse_ms)
                }
            } else {
                let states = primary.dfa_lex_gpu(src)?;
                let toks = tokens_from_states(src, &states);
                let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let t1 = Instant::now();
                let mut module = Parser::new(src, &toks).parse_module()?;
                optimize_mir_module_for_abi(&mut module, opt_level, abi);
                let parse_ms = t1.elapsed().as_secs_f64() * 1000.0;
                (module, lex_ms, parse_ms)
            }
        } else {
            let t0 = Instant::now();
            let gs = primary.dfa_lex_gpu(src)?;
            let cs = dfa_monoid_scan_states(src);
            if gs != cs {
                return Err("GPU DFA states != CPU oracle!".into());
            }
            let toks = tokens_from_states(src, &gs);
            let lex_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let mut module = Parser::new(src, &toks).parse_module()?;
            optimize_mir_module_for_abi(&mut module, opt_level, abi);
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
        optimize_mir_module_for_abi(&mut module, opt_level, abi);
        let parse_ms = t1.elapsed().as_secs_f64() * 1000.0;
        (module, lex_ms, parse_ms)
    };
    let _ = &mut module;

    let t2 = Instant::now();
    let res = if let Some(p) = pool {
        let gres = p.codegen_module_multi_gpu(&module, abi)?;
        if backend == "verify" {
            verify_gpu_vs_cpu_codegen(&module, &gres, abi)?;
        }
        gres
    } else {
        codegen_module_cpu(&module, abi)?
    };
    let cg_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let label = match pool {
        Some(p) => format_gpu_label(p),
        None => "CPU-oracle".to_string(),
    };
    Ok((res, label, lex_ms, parse_ms, cg_ms))
}

fn compile_bytes(
    src: &[u8],
    backend: &str,
    gpu_spec: &str,
    gpu_backend: &str,
    abi: TargetAbi,
    opt_level: OptLevel,
) -> Result<(CodegenResult, String, f64, f64, f64), String> {
    let pool = init_gpu_for_backend(backend, gpu_spec, gpu_backend)?;
    compile_bytes_with_pool(src, backend, pool.as_ref(), abi, opt_level)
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

#[cfg(any(windows, all(unix, target_arch = "x86_64"), test))]
fn expected_bench_val(idx: usize, a: i64, b: i64) -> i64 {
    let k = ((idx % 97) + 3) as i64;
    let mut acc = a + k;
    for i in 0..4i64 {
        acc += (b ^ i) + a;
    }
    acc
}

#[cfg(any(windows, all(unix, target_arch = "x86_64"), test))]
fn sample_bench_indices(num_funcs: usize) -> Vec<usize> {
    if num_funcs == 0 {
        return Vec::new();
    }
    let raw = [
        0,
        1,
        num_funcs / 4,
        (num_funcs / 2).saturating_sub(1),
        num_funcs / 2,
        (num_funcs / 2 + 1).min(num_funcs - 1),
        (3 * num_funcs) / 4,
        num_funcs - 1,
    ];
    let mut out = Vec::with_capacity(raw.len());
    for idx in raw {
        if idx < num_funcs && !out.contains(&idx) {
            out.push(idx);
        }
    }
    out
}

fn verify_bench_execution(
    res: &CodegenResult,
    num_funcs: usize,
    gpu_count: usize,
) -> Result<(), String> {
    if res.metas.len() != num_funcs {
        return Err(format!(
            "bench execution verify failed: expected {num_funcs} metas, got {}",
            res.metas.len()
        ));
    }
    if let Some((bad_idx, m)) = res.metas.iter().enumerate().find(|(_, m)| m.status != 0) {
        return Err(format!(
            "bench execution verify failed: fn f_{bad_idx} has non-zero status {}",
            m.status
        ));
    }
    #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
    {
        let indices = sample_bench_indices(num_funcs);
        let inputs = [(13i64, 42i64), (-7i64, 99i64)];
        for &idx in &indices {
            let fn_name = format!("f_{idx}");
            for &(a, b) in &inputs {
                let got = if res.abi.is_aarch64() {
                    gpurustc_codegen::aarch64::emu_exec_aarch64_i64(res, &fn_name, &[a, b])?
                } else {
                    gpurustc_codegen::jit_exec_i64(res, &fn_name, &[a, b])?
                };
                let expected = expected_bench_val(idx, a, b);
                if got != expected {
                    return Err(format!(
                        "bench execution mismatch on {fn_name}({a}, {b}): got {got}, expected {expected}"
                    ));
                }
            }
        }
        let checked = indices.len();
        println!(
            "  [VERIFY-EXEC] PASS: {checked}/{checked} sampled functions across {gpu_count} GPU(s) matched CPU runtime oracle exactly!"
        );
        Ok(())
    }
    #[cfg(not(any(windows, all(unix, target_arch = "x86_64"))))]
    {
        if num_funcs > 0 && res.code.is_empty() {
            return Err("bench execution verify failed: emitted code buffer is empty".to_string());
        }
        println!(
            "  [VERIFY-EXEC] PASS (metadata check): {num_funcs} functions across {gpu_count} GPU(s) emitted {} B with status=0 (JIT skipped on this target)",
            res.code.len()
        );
        Ok(())
    }
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn rustc_version_string(rustc_bin: &str) -> Result<String, String> {
    let out = std::process::Command::new(rustc_bin)
        .arg("--version")
        .output()
        .map_err(|e| format!("failed to execute `{rustc_bin} --version`: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("`{rustc_bin} --version` failed: {}", stderr.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn bench_rustc_opt_level(
    rustc_bin: &str,
    rs_path: &Path,
    opt_level: u8,
    unique_tag: &str,
) -> Result<f64, String> {
    let rlib_path = std::env::temp_dir().join(format!(
        "gpurustc_bench_{unique_tag}_o{opt_level}.rlib"
    ));
    let _rlib_guard = TempFileGuard(rlib_path.clone());

    let t0 = Instant::now();
    let out = std::process::Command::new(rustc_bin)
        .arg("--crate-type")
        .arg("lib")
        .arg("--crate-name")
        .arg("gpurustc_bench_tmp")
        .arg("-C")
        .arg(format!("opt-level={opt_level}"))
        .arg("-o")
        .arg(&rlib_path)
        .arg(rs_path)
        .output()
        .map_err(|e| format!("failed to spawn `{rustc_bin} -C opt-level={opt_level}`: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "`{rustc_bin} -C opt-level={opt_level}` failed ({}): {}",
            out.status,
            stderr.trim()
        ));
    }
    // `_rlib_guard` drops immediately here, deleting the temporary `.rlib` file.
    Ok(elapsed_ms)
}

fn format_rustc_compare_table(
    gpurustc_label: &str,
    rustc_ver: &str,
    num_funcs: usize,
    lines: usize,
    mb: f64,
    gpurustc_ms: f64,
    rustc_o0_ms: f64,
    rustc_o3_ms: f64,
) -> String {
    let gpu_name = format!("gpurustc ({gpurustc_label})");
    let o0_name = "rustc -O0";
    let o3_name = "rustc -O3";
    let name_w = gpu_name
        .len()
        .max(o0_name.len())
        .max(o3_name.len())
        .max("Compiler".len());

    let kloc = lines as f64 / 1000.0;
    let gpu_kloc_s = kloc / (gpurustc_ms / 1000.0).max(1e-9);
    let o0_kloc_s = kloc / (rustc_o0_ms / 1000.0).max(1e-9);
    let o3_kloc_s = kloc / (rustc_o3_ms / 1000.0).max(1e-9);

    let speedup_o0 = rustc_o0_ms / gpurustc_ms.max(1e-9);
    let speedup_o3 = rustc_o3_ms / gpurustc_ms.max(1e-9);

    let rule = format!(
        "  +-{:-<name_w$}-+------------+------------+------------------+",
        ""
    );

    let mut out = String::new();
    out.push_str(&format!(
        "\n[gpurustc vs rustc] {num_funcs} funcs ({lines} LOC, {mb:.2} MB) | {rustc_ver}\n"
    ));
    out.push_str(&rule);
    out.push('\n');
    out.push_str(&format!(
        "  | {:<name_w$} | {:>10} | {:>10} | {:>16} |\n",
        "Compiler", "Compile ms", "kLOC/s", "gpurustc Speedup"
    ));
    out.push_str(&rule);
    out.push('\n');
    out.push_str(&format!(
        "  | {:<name_w$} | {:>10.2} | {:>10.1} | {:>16} |\n",
        gpu_name, gpurustc_ms, gpu_kloc_s, "1.0x (baseline)"
    ));
    out.push_str(&format!(
        "  | {:<name_w$} | {:>10.2} | {:>10.1} | {:>16} |\n",
        o0_name,
        rustc_o0_ms,
        o0_kloc_s,
        format!("{speedup_o0:.1}x")
    ));
    out.push_str(&format!(
        "  | {:<name_w$} | {:>10.2} | {:>10.1} | {:>16} |\n",
        o3_name,
        rustc_o3_ms,
        o3_kloc_s,
        format!("{speedup_o3:.1}x")
    ));
    out.push_str(&rule);
    out
}

fn run_compare_rustc(
    src: &str,
    gpurustc_label: &str,
    num_funcs: usize,
    lines: usize,
    mb: f64,
    gpurustc_ms: f64,
) -> Result<String, String> {
    let rustc_bin = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let rustc_ver = rustc_version_string(&rustc_bin)?;

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let unique_tag = format!("{}_{}", std::process::id(), nanos);
    let rs_path = std::env::temp_dir().join(format!("gpurustc_bench_{unique_tag}.rs"));
    let _rs_guard = TempFileGuard(rs_path.clone());

    let rustc_src = format!("#![allow(unused)]\n{src}");
    std::fs::write(&rs_path, rustc_src.as_bytes())
        .map_err(|e| format!("failed to write temp source {}: {e}", rs_path.display()))?;

    let rustc_o0_ms = bench_rustc_opt_level(&rustc_bin, &rs_path, 0, &unique_tag)?;
    let rustc_o3_ms = bench_rustc_opt_level(&rustc_bin, &rs_path, 3, &unique_tag)?;

    Ok(format_rustc_compare_table(
        gpurustc_label,
        &rustc_ver,
        num_funcs,
        lines,
        mb,
        gpurustc_ms,
        rustc_o0_ms,
        rustc_o3_ms,
    ))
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

/// Allocate executable memory once (POSIX W^X `mmap`/`mprotect`) and time `iters`
/// invocations of a compiled x86-64 SysV function.
#[cfg(all(unix, target_arch = "x86_64"))]
fn jit_bench_i64(
    res: &CodegenResult,
    fn_name: &str,
    args: &[i64],
    iters: usize,
) -> Result<(i64, f64), String> {
    use core::ffi::{c_int, c_void};

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const PROT_EXEC: c_int = 4;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(target_os = "macos")]
    const MAP_ANONYMOUS: c_int = 0x1000;
    #[cfg(not(target_os = "macos"))]
    const MAP_ANONYMOUS: c_int = 0x20;
    const MAP_FAILED: *mut c_void = (!0usize) as *mut c_void;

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
        let mem = mmap(
            core::ptr::null_mut(),
            alloc_sz,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        );
        if mem.is_null() || mem == MAP_FAILED {
            return Err("mmap(RW) failed for JIT benchmark buffer".into());
        }
        core::ptr::copy_nonoverlapping(res.code.as_ptr(), mem as *mut u8, res.code.len());
        if mprotect(mem, alloc_sz, PROT_READ | PROT_EXEC) != 0 {
            let _ = munmap(mem, alloc_sz);
            return Err("mprotect(RX) failed for JIT benchmark buffer".into());
        }
        let entry = (mem as *const u8).add(meta.code_offset as usize);
        let f: extern "C" fn(i64, i64, i64, i64) -> i64 = core::mem::transmute(entry);
        let a0 = *args.first().unwrap_or(&0);
        let a1 = *args.get(1).unwrap_or(&0);
        let a2 = *args.get(2).unwrap_or(&0);
        let a3 = *args.get(3).unwrap_or(&0);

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
        let _ = munmap(mem, alloc_sz);
        Ok((last, exec_ms))
    }
}

pub(crate) fn codegen_mir_module(
    module: &MirModule,
    backend: &str,
    gpu_spec: &str,
    gpu_backend: &str,
    abi: TargetAbi,
) -> Result<(CodegenResult, String, f64), String> {
    let pool = init_gpu_for_backend(backend, gpu_spec, gpu_backend)?;
    let t0 = Instant::now();
    let res = if let Some(ref p) = pool {
        let gres = p.codegen_module_multi_gpu(module, abi)?;
        if backend == "verify" {
            verify_gpu_vs_cpu_codegen(module, &gres, abi)?;
        }
        gres
    } else {
        codegen_module_cpu(module, abi)?
    };
    let cg_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let label = match pool {
        Some(ref p) => format_gpu_label(p),
        None => "CPU-oracle".to_string(),
    };
    Ok((res, label, cg_ms))
}

fn count_file_lines(data: &[u8]) -> usize {
    let mut lines = data.iter().filter(|&&b| b == b'\n').count();
    if !data.is_empty() && *data.last().unwrap() != b'\n' {
        lines += 1;
    }
    lines
}

fn corpus_io_workers(file_count: usize) -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16)
        .min(file_count.max(1))
}

fn stat_files_parallel(rs_files: &[PathBuf]) -> Result<Vec<usize>, String> {
    if rs_files.is_empty() {
        return Ok(Vec::new());
    }
    let workers = corpus_io_workers(rs_files.len());
    if workers <= 1 || rs_files.len() < 16 {
        let mut sizes = Vec::with_capacity(rs_files.len());
        for p in rs_files {
            let len = std::fs::metadata(p)
                .map_err(|e| format!("failed to stat {}: {e}", p.display()))?
                .len();
            sizes.push(usize::try_from(len).map_err(|_| format!("file too large: {}", p.display()))?);
        }
        return Ok(sizes);
    }
    let chunk = rs_files.len().div_ceil(workers);
    let parts: Vec<Result<Vec<usize>, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = rs_files
            .chunks(chunk)
            .map(|paths| {
                s.spawn(move || {
                    let mut out = Vec::with_capacity(paths.len());
                    for p in paths {
                        let len = std::fs::metadata(p)
                            .map_err(|e| format!("failed to stat {}: {e}", p.display()))?
                            .len();
                        out.push(
                            usize::try_from(len)
                                .map_err(|_| format!("file too large: {}", p.display()))?,
                        );
                    }
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("stat worker panicked".into())))
            .collect()
    });
    let mut all = Vec::with_capacity(rs_files.len());
    for part in parts {
        all.extend(part?);
    }
    Ok(all)
}

/// Fill a single preallocated buffer directly from `(path, expected_len)` entries in parallel
/// using disjoint `split_at_mut` slices. Returns `Ok(None)` if any file changed size on disk.
fn read_entries_into_buf_parallel(
    entries: &[(&Path, usize)],
    workers: usize,
) -> Result<Option<(Vec<u8>, usize)>, String> {
    use std::io::Read;
    if entries.is_empty() {
        return Ok(Some((Vec::new(), 0)));
    }
    let mut total_bytes = 0usize;
    let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(entries.len());
    for (idx, &(_, len)) in entries.iter().enumerate() {
        if idx > 0 {
            total_bytes = total_bytes.checked_add(1).ok_or("corpus size overflow")?;
        }
        let start = total_bytes;
        total_bytes = total_bytes.checked_add(len).ok_or("corpus size overflow")?;
        offsets.push((start, len));
    }

    let mut buf = Vec::with_capacity(total_bytes);
    unsafe {
        buf.set_len(total_bytes);
    }

    let use_workers = workers.clamp(1, 16).min(entries.len());
    if use_workers <= 1 || entries.len() < 8 {
        let mut lines = 0usize;
        for (idx, (&(path, _), &(start, len))) in entries.iter().zip(offsets.iter()).enumerate() {
            if idx > 0 {
                buf[start - 1] = b'\n';
            }
            let mut f = std::fs::File::open(path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            let dst = &mut buf[start..start + len];
            if f.read_exact(dst).is_err() {
                return Ok(None);
            }
            let mut extra = [0u8; 1];
            if f.read(&mut extra).unwrap_or(0) != 0 {
                return Ok(None);
            }
            lines += count_file_lines(dst);
        }
        return Ok(Some((buf, lines)));
    }

    let chunk = entries.len().div_ceil(use_workers);
    // Split `buf` into exact disjoint mutable byte ranges aligned to each worker's file chunk.
    let mut slices: Vec<(&[(&Path, usize)], &[(usize, usize)], usize, &mut [u8])> =
        Vec::with_capacity(use_workers);
    let mut rem_buf = buf.as_mut_slice();
    let mut consumed = 0usize;
    let mut entry_pos = 0usize;
    while entry_pos < entries.len() {
        let end_pos = (entry_pos + chunk).min(entries.len());
        let chunk_entries = &entries[entry_pos..end_pos];
        let chunk_offsets = &offsets[entry_pos..end_pos];
        let base = if entry_pos == 0 {
            0
        } else {
            chunk_offsets[0].0 - 1 // include preceding '\n' separator
        };
        let last = chunk_offsets[chunk_offsets.len() - 1];
        let chunk_end = last.0 + last.1;
        debug_assert_eq!(base, consumed);
        let seg_len = chunk_end - consumed;
        let (head, tail) = rem_buf.split_at_mut(seg_len);
        slices.push((chunk_entries, chunk_offsets, base, head));
        rem_buf = tail;
        consumed = chunk_end;
        entry_pos = end_pos;
    }

    let results: Vec<Result<Option<usize>, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = slices
            .into_iter()
            .map(|(chunk_entries, chunk_offsets, base, dst_chunk)| {
                s.spawn(move || {
                    let mut local_lines = 0usize;
                    for (&(path, _), &(abs_start, len)) in
                        chunk_entries.iter().zip(chunk_offsets.iter())
                    {
                        let rel_start = abs_start - base;
                        if rel_start > 0 {
                            dst_chunk[rel_start - 1] = b'\n';
                        }
                        let mut f = std::fs::File::open(path)
                            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
                        let dst = &mut dst_chunk[rel_start..rel_start + len];
                        if f.read_exact(dst).is_err() {
                            return Ok(None);
                        }
                        let mut extra = [0u8; 1];
                        if f.read(&mut extra).unwrap_or(0) != 0 {
                            return Ok(None);
                        }
                        local_lines += count_file_lines(dst);
                    }
                    Ok(Some(local_lines))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("corpus read worker panicked".into())))
            .collect()
    });

    let mut total_lines = 0usize;
    for r in results {
        match r? {
            Some(l) => total_lines += l,
            None => return Ok(None),
        }
    }
    Ok(Some((buf, total_lines)))
}

fn load_corpus_single_sequential(rs_files: &[PathBuf]) -> Result<(Vec<u8>, usize), String> {
    let mut buf = Vec::new();
    let mut total_lines = 0usize;
    for (idx, path) in rs_files.iter().enumerate() {
        let data = std::fs::read(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        total_lines += count_file_lines(&data);
        if idx > 0 {
            buf.push(b'\n');
        }
        buf.extend_from_slice(&data);
    }
    Ok((buf, total_lines))
}

fn load_corpus_single_parallel(rs_files: &[PathBuf]) -> Result<(Vec<u8>, usize, f64, usize), String> {
    let t0 = Instant::now();
    let workers = corpus_io_workers(rs_files.len());
    let sizes = stat_files_parallel(rs_files)?;
    let entries: Vec<(&Path, usize)> = rs_files
        .iter()
        .zip(sizes.iter())
        .map(|(p, &sz)| (p.as_path(), sz))
        .collect();
    if let Some((buf, lines)) = read_entries_into_buf_parallel(&entries, workers)? {
        return Ok((buf, lines, t0.elapsed().as_secs_f64() * 1000.0, workers));
    }
    let (buf, lines) = load_corpus_single_sequential(rs_files)?;
    Ok((buf, lines, t0.elapsed().as_secs_f64() * 1000.0, 1))
}

fn load_corpus_shards_parallel(
    rs_files: &[PathBuf],
    num_shards: usize,
) -> Result<(Vec<Vec<u8>>, usize, f64, usize), String> {
    let t0 = Instant::now();
    let k = num_shards.max(1);
    let workers = corpus_io_workers(rs_files.len());
    let sizes = stat_files_parallel(rs_files)?;

    // Largest-first greedy bin-pack on metadata BEFORE reading any file bytes.
    let mut order: Vec<usize> = (0..rs_files.len()).collect();
    order.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]).then_with(|| a.cmp(&b)));
    let mut shard_sizes = vec![0usize; k];
    let mut shard_entries: Vec<Vec<(&Path, usize)>> = (0..k).map(|_| Vec::new()).collect();
    for file_idx in order {
        let sz = sizes[file_idx];
        let mut best = 0usize;
        for s in 1..k {
            if shard_sizes[s] < shard_sizes[best] {
                best = s;
            }
        }
        if !shard_entries[best].is_empty() {
            shard_sizes[best] += 1;
        }
        shard_entries[best].push((rs_files[file_idx].as_path(), sz));
        shard_sizes[best] += sz;
    }

    let per_shard_workers = (workers / k).max(1);
    let shard_results: Vec<Result<Option<(Vec<u8>, usize)>, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = shard_entries
            .iter()
            .map(|entries| s.spawn(move || read_entries_into_buf_parallel(entries, per_shard_workers)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("shard loader panicked".into())))
            .collect()
    });

    let mut shards = Vec::with_capacity(k);
    let mut total_lines = 0usize;
    let mut need_fallback = false;
    for r in shard_results {
        match r? {
            Some((buf, lines)) => {
                total_lines += lines;
                shards.push(buf);
            }
            None => {
                need_fallback = true;
                break;
            }
        }
    }
    if !need_fallback {
        return Ok((shards, total_lines, t0.elapsed().as_secs_f64() * 1000.0, workers));
    }

    // Fallback if any file changed size between stat and read.
    let mut files: Vec<(PathBuf, Vec<u8>)> = Vec::with_capacity(rs_files.len());
    let mut fb_lines = 0usize;
    for path in rs_files {
        let data = std::fs::read(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        fb_lines += count_file_lines(&data);
        files.push((path.clone(), data));
    }
    let shards = partition_files_balanced(&files, k);
    Ok((shards, fb_lines, t0.elapsed().as_secs_f64() * 1000.0, 1))
}

#[allow(dead_code)]
fn partition_files_balanced(files: &[(PathBuf, Vec<u8>)], k: usize) -> Vec<Vec<u8>> {
    let num_shards = k.max(1);
    let mut order: Vec<usize> = (0..files.len()).collect();
    order.sort_by(|&a, &b| files[b].1.len().cmp(&files[a].1.len()).then_with(|| a.cmp(&b)));

    let mut shard_sizes = vec![0usize; num_shards];
    let mut shards: Vec<Vec<u8>> = (0..num_shards).map(|_| Vec::new()).collect();

    for file_idx in order {
        let data = &files[file_idx].1;
        let mut best = 0usize;
        for s in 1..num_shards {
            if shard_sizes[s] < shard_sizes[best] {
                best = s;
            }
        }
        if !shards[best].is_empty() {
            shards[best].push(b'\n');
            shard_sizes[best] += 1;
        }
        shards[best].extend_from_slice(data);
        shard_sizes[best] += data.len();
    }
    shards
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
    eprintln!(
        "gpurustc v{} — 6-ISA GPU-Accelerated Rust Compiler (NVIDIA CUDA + AMD HIP)",
        env!("CARGO_PKG_VERSION")
    );
    eprintln!("Usage:");
    eprintln!("  gpurustc compile <file.rs> -o <out.obj|out.o> [--emit coff|elf|aarch64|riscv32imac|thumbv7em|thumbv6m|xtensa-esp32s3] [--target win64|sysv|aarch64|riscv32imac|thumbv7em|thumbv6m|xtensa-esp32s3] [--opt-level 0|1|2|s] [--backend auto|gpu|cuda|hip|cpu|verify] [--gpu-backend auto|cuda|hip] [--gpus auto|all|0|0,1] [--no-opt]");
    eprintln!("  gpurustc run <file.rs> --fn <name> [--arg <i64> ...] [--opt-level 0|1|2|s] [--backend auto|gpu|cuda|hip|cpu|verify] [--gpu-backend auto|cuda|hip] [--gpus auto|all|0|0,1] [--no-opt]");
    eprintln!("  gpurustc bench-exec <file.rs> --fn <name> [--arg <i64> ...] [--iters 1000] [--opt-level 0|1|2|s] [--backend auto|gpu|cuda|hip|cpu|verify] [--gpu-backend auto|cuda|hip] [--gpus auto|all|0|0,1] [--no-opt]");
    eprintln!("  gpurustc bench [--funcs 10000] [--target win64|sysv|aarch64|riscv32imac|thumbv7em|thumbv6m|xtensa-esp32s3] [--opt-level 0|1|2|s] [--backend auto|gpu|cuda|hip|cpu|verify] [--gpu-backend auto|cuda|hip] [--gpus auto|all|0|0,1] [--dump-src <path.rs>] [--compare-rustc] [--verify-exec] [--no-opt]");
    eprintln!("  gpurustc corpus <dir> [--backend auto|gpu|cuda|hip|cpu|verify] [--gpu-backend auto|cuda|hip] [--gpus auto|all|0|0,1]");
    eprintln!("  gpurustc mir-compile <file.mir> [--fn <name> --arg <i64> ...] [-o <out.obj|out.o>] [--emit coff|elf|aarch64|riscv32imac|thumbv7em|thumbv6m|xtensa-esp32s3] [--target win64|sysv|aarch64|riscv32imac|thumbv7em|thumbv6m|xtensa-esp32s3] [--opt-level 0|1|2|s] [--backend auto|gpu|cuda|hip|cpu|verify] [--gpu-backend auto|cuda|hip] [--gpus auto|all|0|0,1] [--no-opt]");
    eprintln!("  gpurustc doctor");
    eprintln!("  gpurustc cargo-stats <summary.ndjson>");
    eprintln!("  gpurustc daemon start|status|stop [--background] [--gpus auto|all|0,1] [--gpu-backend auto|cuda|hip] [--cache-mb auto|N] [--idle-secs 600]");
    eprintln!("  gpurustc wrap <rustc> <rustc-args...>   (or set RUSTC_WRAPPER=gpurustc)");
    eprintln!("  gpurustc --version | --help");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }
    if matches!(args[1].as_str(), "--version" | "-V") {
        println!("gpurustc {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if matches!(args[1].as_str(), "--help" | "-h") {
        print_usage();
        return;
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
    let mut gpu_backend = std::env::var("GPURUSTC_GPU_BACKEND")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "auto".to_string());
    let mut gpu_spec = std::env::var("GPURUSTC_GPUS")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "auto".to_string());
    let mut opt_level = std::env::var("GPURUSTC_OPT_LEVEL")
        .ok()
        .and_then(|v| OptLevel::parse(&v).ok())
        .unwrap_or(OptLevel::O2);
    let mut target_override: Option<TargetAbi> = None;
    let mut gi = 2;
    while gi < args.len() {
        if args[gi] == "--backend" && gi + 1 < args.len() {
            backend = args[gi + 1].clone();
            gi += 2;
        } else if let Some(rest) = args[gi].strip_prefix("--backend=") {
            backend = rest.to_string();
            gi += 1;
        } else if args[gi] == "--gpu-backend" && gi + 1 < args.len() {
            gpu_backend = args[gi + 1].clone();
            gi += 2;
        } else if let Some(rest) = args[gi].strip_prefix("--gpu-backend=") {
            gpu_backend = rest.to_string();
            gi += 1;
        } else if args[gi] == "--gpus" && gi + 1 < args.len() {
            gpu_spec = args[gi + 1].clone();
            gi += 2;
        } else if let Some(rest) = args[gi].strip_prefix("--gpus=") {
            gpu_spec = rest.to_string();
            gi += 1;
        } else if args[gi] == "--opt-level" && gi + 1 < args.len() {
            opt_level = OptLevel::parse(&args[gi + 1]).unwrap_or_else(|e| {
                eprintln!("ERROR: {e}");
                std::process::exit(1);
            });
            gi += 2;
        } else if let Some(rest) = args[gi].strip_prefix("--opt-level=") {
            opt_level = OptLevel::parse(rest).unwrap_or_else(|e| {
                eprintln!("ERROR: {e}");
                std::process::exit(1);
            });
            gi += 1;
        } else if args[gi] == "--target" && gi + 1 < args.len() {
            target_override = Some(TargetAbi::from_target_triple(&args[gi + 1]).unwrap_or_else(|| {
                eprintln!("ERROR: unsupported --target '{}'", args[gi + 1]);
                std::process::exit(1);
            }));
            gi += 2;
        } else if let Some(rest) = args[gi].strip_prefix("--target=") {
            target_override = Some(TargetAbi::from_target_triple(rest).unwrap_or_else(|| {
                eprintln!("ERROR: unsupported --target '{rest}'");
                std::process::exit(1);
            }));
            gi += 1;
        } else {
            gi += 1;
        }
    }
    if args.iter().any(|a| a == "--no-opt") {
        opt_level = OptLevel::O0;
    }

    match args[1].as_str() {
        "doctor" => {
            std::process::exit(doctor::run_doctor());
        }
        "daemon" => {
            std::process::exit(daemon::run_daemon_cli(&args[2..]));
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
            let abi = if let Some(t) = target_override {
                t
            } else {
                match emit_fmt.as_str() {
                    "coff" => TargetAbi::Win64,
                    "elf" => TargetAbi::SysV,
                    "riscv32" | "rv32" | "riscv32imac" => TargetAbi::Riscv32Imac,
                    "thumb" | "thumbv7m" | "thumbv7em" | "cortex-m" => TargetAbi::Thumbv7em,
                    "thumbv6m" | "thumb1" | "cortex-m0" | "armv6m" => TargetAbi::Thumbv6m,
                    "xtensa" | "esp32s3" | "xtensa-esp32s3" | "xtensa-esp32s3-none-elf" | "lx7" => TargetAbi::XtensaEsp32s3,
                    "aarch64" | "arm64" | "aarch64-linux" => TargetAbi::Aarch64,
                    other => {
                        eprintln!("ERROR: unsupported --emit format '{other}' (expected 'coff', 'elf', 'riscv32imac', 'thumbv7em', 'thumbv6m', or 'xtensa-esp32s3')");
                        std::process::exit(1);
                    }
                }
            };
            let src = std::fs::read(input).expect("read input");
            let (res, label, lex_ms, parse_ms, cg_ms) =
                compile_bytes(&src, &backend, &gpu_spec, &gpu_backend, abi, opt_level).unwrap_or_else(|e| {
                    eprintln!("ERROR: {e}");
                    std::process::exit(1);
                });
            let obj = write_object_file(&res).unwrap_or_else(|e| {
                eprintln!("ERROR: {e}");
                std::process::exit(1);
            });
            std::fs::write(&out_path, &obj).expect("write obj");
            println!(
                "[gpurustc] {label} | target={} | opt={} | {} funcs -> {} ({} B .text, {} B obj) | lex={lex_ms:.2}ms parse={parse_ms:.2}ms codegen={cg_ms:.2}ms",
                abi.short_name(),
                opt_level.as_flag_str(),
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
                } else if args[i] == "--backend" || args[i] == "--gpu-backend" || args[i] == "--gpus" {
                    i += 2;
                } else if args[i] == "--verify-exec"
                    || args[i].starts_with("--backend=")
                    || args[i].starts_with("--gpu-backend=")
                    || args[i].starts_with("--gpus=")
                {
                    i += 1;
                } else {
                    i += 1;
                }
            }
            let src = std::fs::read(input).expect("read input");
            let (res, label, lex_ms, parse_ms, cg_ms) =
                compile_bytes(&src, &backend, &gpu_spec, &gpu_backend, TargetAbi::host_default(), opt_level)
                    .unwrap_or_else(|e| {
                        eprintln!("ERROR: {e}");
                        std::process::exit(1);
                    });
            #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
            {
                let val = gpurustc_codegen::jit_exec_i64(&res, &fn_name, &fn_args)
                    .unwrap_or_else(|e| {
                        eprintln!("JIT ERROR: {e}");
                        std::process::exit(1);
                    });
                println!("[gpurustc] {label} | lex={lex_ms:.2}ms parse={parse_ms:.2}ms codegen={cg_ms:.2}ms");
                println!("{fn_name}({fn_args:?}) = {val}");
            }
            #[cfg(not(any(windows, all(unix, target_arch = "x86_64"))))]
            {
                let _ = (res, label, lex_ms, parse_ms, cg_ms, fn_name, fn_args);
                eprintln!("ERROR: in-memory JIT execution is implemented on x86-64 Windows/Unix");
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
                } else if args[i] == "--backend" || args[i] == "--gpu-backend" || args[i] == "--gpus" {
                    i += 2;
                } else if args[i] == "--verify-exec"
                    || args[i].starts_with("--backend=")
                    || args[i].starts_with("--gpu-backend=")
                    || args[i].starts_with("--gpus=")
                {
                    i += 1;
                } else {
                    i += 1;
                }
            }
            let src = std::fs::read(input).expect("read input");
            let (res, label, lex_ms, parse_ms, cg_ms) =
                compile_bytes(&src, &backend, &gpu_spec, &gpu_backend, TargetAbi::host_default(), opt_level)
                    .unwrap_or_else(|e| {
                        eprintln!("ERROR: {e}");
                        std::process::exit(1);
                    });
            let compile_ms = lex_ms + parse_ms + cg_ms;
            #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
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
            #[cfg(not(any(windows, all(unix, target_arch = "x86_64"))))]
            {
                let _ = (res, label, compile_ms, fn_name, fn_args, iters);
                eprintln!("ERROR: bench-exec JIT is implemented on x86-64 Windows/Unix");
                std::process::exit(1);
            }
        }
        "bench" => {
            let mut num_funcs = 5000usize;
            let mut dump_src: Option<PathBuf> = None;
            let compare_rustc = args.iter().any(|a| a == "--compare-rustc");
            let verify_exec = args.iter().any(|a| a == "--verify-exec") || backend == "verify";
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
            let pool = init_gpu_for_backend(&backend, &gpu_spec, &gpu_backend).unwrap_or_else(|e| {
                eprintln!("ERROR: {e}");
                std::process::exit(1);
            });
            let gpu_count = pool.as_ref().map(|p| p.device_count()).unwrap_or(0);
            let bench_abi = target_override.unwrap_or_else(TargetAbi::host_default);
            let (res, label, lex_ms, parse_ms, cg_ms) = compile_bytes_with_pool(
                src.as_bytes(),
                &backend,
                pool.as_ref(),
                bench_abi,
                opt_level,
            )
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
                "  breakdown: lex={lex_ms:.2} ms ({lex_pct:.1}%) | parse={parse_ms:.2} ms ({parse_pct:.1}%) | {} codegen={cg_ms:.2} ms ({cg_pct:.1}%, {cg_mb_s:.2} MB/s out)",
                bench_abi.short_name()
            );
            println!(
                "  emitted {} machine code: {} bytes across {} functions",
                bench_abi.short_name(),
                res.code.len(),
                res.metas.len()
            );

            if verify_exec {
                if bench_abi.is_mcu() {
                    let mut mmio = gpurustc_codegen::emu_mcu::MmioBank::default();
                    for idx in sample_bench_indices(num_funcs) {
                        let fname = format!("f_{idx}");
                        for &(a, b) in &[(0i64, 0i64), (7, 13), (42, 99)] {
                            let got = gpurustc_codegen::emu_mcu::emu_exec_i32(&res, &fname, &[a as i32, b as i32], &mut mmio)
                                .unwrap_or_else(|e| {
                                    eprintln!("ERROR (MCU --verify-exec {fname}): {e}");
                                    std::process::exit(1);
                                });
                            let exp = expected_bench_val(idx, a, b) as i32;
                            if got != exp {
                                eprintln!("ERROR (MCU --verify-exec): {fname}({a},{b}) got {got}, expected {exp}");
                                std::process::exit(1);
                            }
                        }
                    }
                    println!("  [VERIFY-MCU-EMU] PASS ({}, 8 sample fns x 3 inputs)", bench_abi.short_name());
                } else if let Err(e) = verify_bench_execution(&res, num_funcs, gpu_count) {
                    eprintln!("ERROR (--verify-exec): {e}");
                    std::process::exit(1);
                }
            }

            if backend == "verify" {
                if let Some(ref p) = pool {
                    if p.device_count() > 1 {
                        match p.compile_source_multi_gpu_e2e(
                            src.as_bytes(),
                            bench_abi,
                        ) {
                            Ok(Some((e2e_res, e2e_lex_ms, e2e_parse_ms, e2e_cg_ms))) => {
                                println!(
                                    "  [VERIFY-E2E] GPU ({}) [100% VRAM E2E]: lex={e2e_lex_ms:.2} ms parse={e2e_parse_ms:.2} ms codegen={e2e_cg_ms:.2} ms",
                                    p.label()
                                );
                                if bench_abi.is_mcu() {
                                    let mut mmio = gpurustc_codegen::emu_mcu::MmioBank::default();
                                    let step = (num_funcs / 8).max(1);
                                    for sample in 0..8usize {
                                        let idx = (sample * step).min(num_funcs - 1);
                                        let fname = format!("f_{idx}");
                                        for &(a, b) in &[(0i64, 0i64), (7, 13), (42, 99)] {
                                            let got = gpurustc_codegen::emu_mcu::emu_exec_i32(
                                                &e2e_res,
                                                &fname,
                                                &[a as i32, b as i32],
                                                &mut mmio,
                                            )
                                            .unwrap_or_else(|e| {
                                                eprintln!("ERROR (multi-GPU E2E MCU verify {fname}): {e}");
                                                std::process::exit(1);
                                            });
                                            let exp = expected_bench_val(idx, a, b) as i32;
                                            if got != exp {
                                                eprintln!("ERROR (multi-GPU E2E MCU verify): {fname}({a},{b}) got {got}, expected {exp}");
                                                std::process::exit(1);
                                            }
                                        }
                                    }
                                    println!(
                                        "  [VERIFY-E2E-MCU-EMU] PASS ({}, 8 sample fns x 3 inputs)",
                                        bench_abi.short_name()
                                    );
                                } else if let Err(e) =
                                    verify_bench_execution(&e2e_res, num_funcs, p.device_count())
                                {
                                    eprintln!("ERROR (multi-GPU E2E verify): {e}");
                                    std::process::exit(1);
                                }
                            }
                            Ok(None) => {
                                eprintln!(
                                    "ERROR (multi-GPU E2E verify): E2E fast path returned None for benchmark source"
                                );
                                std::process::exit(1);
                            }
                            Err(e) => {
                                eprintln!("ERROR (multi-GPU E2E verify): {e}");
                                std::process::exit(1);
                            }
                        }
                    }
                }
            }

            if compare_rustc {
                match run_compare_rustc(&src, &label, num_funcs, lines, mb, total_ms) {
                    Ok(table) => println!("{table}"),
                    Err(e) => {
                        eprintln!("ERROR (--compare-rustc): {e}");
                        std::process::exit(1);
                    }
                }
            }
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

            let pool = init_gpu_for_backend(&backend, &gpu_spec, &gpu_backend).unwrap_or_else(|e| {
                eprintln!("ERROR: {e}");
                std::process::exit(1);
            });

            let multi_gpu = pool.as_ref().map(|p| p.device_count() > 1).unwrap_or(false);
            let (total_bytes, total_lines, io_read_ms, io_workers, total_tokens, fn_count, struct_count, impl_count, lex_ms, tok_ms, label) =
                if multi_gpu {
                    let p = pool.as_ref().unwrap();
                    let (mut shards, total_lines, io_read_ms, io_workers) =
                        load_corpus_shards_parallel(&rs_files, p.device_count()).unwrap_or_else(|e| {
                            eprintln!("ERROR: {e}");
                            std::process::exit(1);
                        });
                    shards.retain(|s| !s.is_empty());
                    let total_bytes: usize = shards.iter().map(|s| s.len()).sum();

                    if shards.is_empty() {
                        (
                            0usize,
                            total_lines,
                            io_read_ms,
                            io_workers,
                            0usize,
                            0usize,
                            0usize,
                            0usize,
                            0.0,
                            0.0,
                            format!("GPU ({}) [empty corpus]", p.label()),
                        )
                    } else if backend == "verify" {
                        let t_lex = Instant::now();
                        let shard_results = p
                            .corpus_lex_and_count_multi_gpu(&shards)
                            .unwrap_or_else(|e| {
                                eprintln!("ERROR: multi-GPU DFA lex+stats failed: {e}");
                                std::process::exit(1);
                            });
                        let lex_ms = t_lex.elapsed().as_secs_f64() * 1000.0;

                        if shard_results.len() != shards.len() {
                            eprintln!(
                                "ERROR: multi-GPU shard count mismatch (got {}, expected {})",
                                shard_results.len(),
                                shards.len()
                            );
                            std::process::exit(1);
                        }

                        let mut sum_stats = [0u64; 4];
                        let mut tok_ms = 0.0f64;
                        for (shard_idx, (shard, (states, gpu_stats))) in
                            shards.iter().zip(shard_results.into_iter()).enumerate()
                        {
                            let cpu_states = dfa_monoid_scan_states(shard);
                            if states != cpu_states {
                                let mismatch_pos = states
                                    .iter()
                                    .zip(cpu_states.iter())
                                    .position(|(a, b)| a != b)
                                    .unwrap_or(states.len().min(cpu_states.len()));
                                eprintln!(
                                    "ERROR: GPU DFA states != CPU oracle in shard {shard_idx} at byte {mismatch_pos} (gpu={:?}, cpu={:?})",
                                    states.get(mismatch_pos),
                                    cpu_states.get(mismatch_pos)
                                );
                                std::process::exit(1);
                            }

                            let t_tok = Instant::now();
                            let cpu_stats = gpurustc_lexer::dfa_token_stats(shard, &cpu_states);
                            tok_ms += t_tok.elapsed().as_secs_f64() * 1000.0;
                            if gpu_stats != cpu_stats {
                                eprintln!(
                                    "ERROR: GPU token stats {:?} != CPU DFA reference {:?} in shard {shard_idx}",
                                    gpu_stats, cpu_stats
                                );
                                std::process::exit(1);
                            }
                            for k in 0..4 {
                                sum_stats[k] += gpu_stats[k];
                            }
                        }

                        (
                            total_bytes,
                            total_lines,
                            io_read_ms,
                            io_workers,
                            sum_stats[0] as usize,
                            sum_stats[1] as usize,
                            sum_stats[2] as usize,
                            sum_stats[3] as usize,
                            lex_ms,
                            tok_ms,
                            format!(
                                "GPU ({}) [VERIFIED byte-for-byte + stats vs CPU]",
                                p.label()
                            ),
                        )
                    } else {
                        let t_gpu = Instant::now();
                        let stats = p.corpus_stats_multi_gpu(&shards).unwrap_or_else(|e| {
                            eprintln!("ERROR: multi-GPU corpus stats failed: {e}");
                            std::process::exit(1);
                        });
                        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                        (
                            total_bytes,
                            total_lines,
                            io_read_ms,
                            io_workers,
                            stats[0] as usize,
                            stats[1] as usize,
                            stats[2] as usize,
                            stats[3] as usize,
                            gpu_ms,
                            0.0,
                            format!("GPU ({}) [VRAM stats, zero states D2H]", p.label()),
                        )
                    }
                } else {
                    let (buf, total_lines, io_read_ms, io_workers) =
                        load_corpus_single_parallel(&rs_files).unwrap_or_else(|e| {
                            eprintln!("ERROR: {e}");
                            std::process::exit(1);
                        });
                    let total_bytes = buf.len();

                    if let Some(ref p) = pool {
                        let g = p.primary();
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
                                total_bytes,
                                total_lines,
                                io_read_ms,
                                io_workers,
                                gpu_stats[0] as usize,
                                gpu_stats[1] as usize,
                                gpu_stats[2] as usize,
                                gpu_stats[3] as usize,
                                lex_ms,
                                tok_ms,
                                format!(
                                    "GPU ({}) [VERIFIED byte-for-byte + stats vs CPU]",
                                    p.label()
                                ),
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
                                total_bytes,
                                total_lines,
                                io_read_ms,
                                io_workers,
                                stats[0] as usize,
                                stats[1] as usize,
                                stats[2] as usize,
                                stats[3] as usize,
                                gpu_ms,
                                0.0,
                                format!("GPU ({}) [VRAM stats, zero states D2H]", p.label()),
                            )
                        }
                    } else {
                        let t_lex = Instant::now();
                        let states = dfa_monoid_scan_states(&buf);
                        let lex_ms = t_lex.elapsed().as_secs_f64() * 1000.0;

                        let t_tok = Instant::now();
                        let cpu_stats = gpurustc_lexer::dfa_token_stats(&buf, &states);
                        let tok_ms = t_tok.elapsed().as_secs_f64() * 1000.0;
                        let total_tokens = cpu_stats[0] as usize;
                        let fn_count = cpu_stats[1] as usize;
                        let struct_count = cpu_stats[2] as usize;
                        let impl_count = cpu_stats[3] as usize;
                        (
                            total_bytes,
                            total_lines,
                            io_read_ms,
                            io_workers,
                            total_tokens,
                            fn_count,
                            struct_count,
                            impl_count,
                            lex_ms,
                            tok_ms,
                            "CPU-oracle (DFA stats)".to_string(),
                        )
                    }
                };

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
            println!(
                "  io_read: {io_read_ms:.2} ms (parallel, {io_workers} threads) | wall={:.2} ms",
                io_read_ms + total_ms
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
                } else if args[i] == "--backend" || args[i] == "--gpu-backend" || args[i] == "--gpus" {
                    i += 2;
                } else if args[i] == "--verify-exec"
                    || args[i].starts_with("--backend=")
                    || args[i].starts_with("--gpu-backend=")
                    || args[i].starts_with("--gpus=")
                {
                    i += 1;
                } else {
                    i += 1;
                }
            }

            let abi = if let Some(t) = target_override {
                t
            } else if out_path.is_some() {
                match emit_fmt.as_str() {
                    "coff" => TargetAbi::Win64,
                    "elf" => TargetAbi::SysV,
                    "riscv32" | "rv32" | "riscv32imac" => TargetAbi::Riscv32Imac,
                    "thumb" | "thumbv7m" | "thumbv7em" | "cortex-m" => TargetAbi::Thumbv7em,
                    "thumbv6m" | "thumb1" | "cortex-m0" | "armv6m" => TargetAbi::Thumbv6m,
                    "xtensa" | "esp32s3" | "xtensa-esp32s3" | "xtensa-esp32s3-none-elf" | "lx7" => TargetAbi::XtensaEsp32s3,
                    "aarch64" | "arm64" | "aarch64-linux" => TargetAbi::Aarch64,
                    other => {
                        eprintln!("ERROR: unsupported --emit format '{other}' (expected 'coff', 'elf', 'riscv32imac', 'thumbv7em', 'thumbv6m', or 'xtensa-esp32s3')");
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
            let (mut module, _report) = mir_import::parse_rustc_mir_for_target(&mir_text, abi)
                .unwrap_or_else(|e| {
                    eprintln!("MIR PARSE ERROR: {e}");
                    std::process::exit(1);
                });
            optimize_mir_module_for_abi(&mut module, opt_level, abi);
            let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

            let (res, label, cg_ms) =
                codegen_mir_module(&module, &backend, &gpu_spec, &gpu_backend, abi)
                .unwrap_or_else(|e| {
                    eprintln!("CODEGEN ERROR: {e}");
                    std::process::exit(1);
                });

            if let Some(ref out_p) = out_path {
                let obj = write_object_file(&res).unwrap_or_else(|e| {
                    eprintln!("OBJECT EMIT ERROR: {e}");
                    std::process::exit(1);
                });
                std::fs::write(out_p, &obj).expect("write obj");
                println!(
                    "[gpurustc MIR] {label} | target={} | opt={} | {} funcs -> {} ({} B .text, {} B obj) | mir_parse={parse_ms:.2}ms codegen={cg_ms:.2}ms",
                    abi.short_name(),
                    opt_level.as_flag_str(),
                    res.func_names.len(),
                    out_p.display(),
                    res.code.len(),
                    obj.len()
                );
            }

            if let Some(ref target_fn) = fn_name {
                #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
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
                #[cfg(not(any(windows, all(unix, target_arch = "x86_64"))))]
                {
                    let _ = (target_fn, fn_args);
                    eprintln!("ERROR: in-memory JIT execution is implemented on x86-64 Windows/Unix");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_temp_file_guard_cleans_up() {
        let p = std::env::temp_dir().join(format!(
            "gpurustc_guard_test_{}.tmp",
            std::process::id()
        ));
        std::fs::write(&p, b"hello").unwrap();
        assert!(p.exists());
        {
            let _guard = TempFileGuard(p.clone());
            assert!(p.exists());
        }
        assert!(!p.exists());
    }

    #[test]
    fn test_format_rustc_compare_table() {
        let table = format_rustc_compare_table(
            "GPU (RTX 3090) [100% VRAM E2E]",
            "rustc 1.100.1",
            20000,
            180000,
            3.25,
            5.0,
            5000.0,
            2500.0,
        );
        assert!(table.contains("[gpurustc vs rustc] 20000 funcs (180000 LOC, 3.25 MB) | rustc 1.100.1"));
        assert!(table.contains("gpurustc (GPU (RTX 3090) [100% VRAM E2E])"));
        assert!(table.contains("rustc -O0"));
        assert!(table.contains("rustc -O3"));
        assert!(table.contains("1000.0x"));
        assert!(table.contains("500.0x"));
    }

    #[test]
    fn test_run_compare_rustc_smoke_and_cleanup() {
        let src = generate_bench_source(2);
        let lines = src.lines().count();
        let mb = src.len() as f64 / (1024.0 * 1024.0);
        let table = run_compare_rustc(&src, "CPU-oracle", 2, lines, mb, 1.0)
            .expect("rustc comparison should succeed when rustc is installed");
        assert!(table.contains("rustc -O0"));
        assert!(table.contains("rustc -O3"));
        assert!(table.contains("x"));
    }

    #[test]
    fn test_partition_files_balanced_largest_first_and_separators() {
        let files = vec![
            (PathBuf::from("e.rs"), vec![b'e'; 10]),
            (PathBuf::from("a.rs"), vec![b'a'; 100]),
            (PathBuf::from("b.rs"), vec![b'b'; 50]),
            (PathBuf::from("c.rs"), vec![b'c'; 40]),
            (PathBuf::from("d.rs"), vec![b'd'; 20]),
        ];
        // Largest-first placement across 2 shards (with '\n' separators):
        //   100 -> s0 (100)
        //    50 -> s1 (50)
        //    40 -> s1 (50 + 1 + 40 = 91)
        //    20 -> s1 (91 + 1 + 20 = 112)
        //    10 -> s0 (100 + 1 + 10 = 111)
        let shards = partition_files_balanced(&files, 2);
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].len(), 111);
        assert_eq!(shards[1].len(), 112);
        assert_eq!(shards[0][100], b'\n');
        assert_eq!(shards[1][50], b'\n');
        assert_eq!(shards[1][91], b'\n');

        // k == 0 clamps to 1 shard; empty input yields k empty shards.
        let single = partition_files_balanced(&files, 0);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].len(), 220 + 4);
        let empty = partition_files_balanced(&[], 3);
        assert_eq!(empty.len(), 3);
        assert!(empty.iter().all(|s| s.is_empty()));
    }

    #[test]
    fn test_expected_bench_val_and_verify_bench_execution() {
        // idx=0 -> k=3, a=13, b=42:
        //   acc = 16 + (42^0+13) + (42^1+13) + (42^2+13) + (42^3+13)
        //       = 16 + 55 + 56 + 53 + 54 = 234
        assert_eq!(expected_bench_val(0, 13, 42), 234);
        assert_eq!(sample_bench_indices(0), Vec::<usize>::new());
        assert_eq!(sample_bench_indices(1), vec![0]);
        assert_eq!(sample_bench_indices(2), vec![0, 1]);
        let s100 = sample_bench_indices(100);
        assert_eq!(s100.len(), 8);
        assert!(s100.iter().all(|&idx| idx < 100));

        // Verify CPU-compiled benchmark source matches oracle via verify_bench_execution.
        let num_funcs = 16usize;
        let src = generate_bench_source(num_funcs);
        let (res, label, _, _, _) =
            compile_bytes(src.as_bytes(), "cpu", "auto", "auto", TargetAbi::host_default(), OptLevel::O2)
                .expect("CPU compile of bench source");
        assert_eq!(label, "CPU-oracle");
        verify_bench_execution(&res, num_funcs, 0).expect("bench exec oracle verify");
    }

    #[test]
    fn test_load_corpus_single_and_shards_parallel_match_sequential() {
        let dir = std::env::temp_dir().join(format!(
            "gpurustc_par_corpus_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut paths = Vec::new();
        for i in 0..25usize {
            let p = dir.join(format!("f_{i:02}.rs"));
            let body = if i % 3 == 0 {
                format!("fn a_{i}() {{ let x = {}; }}\n", i * 7) // trailing newline
            } else if i % 3 == 1 {
                format!("pub fn b_{i}(x: i64) -> i64 {{ x + {i} }}") // no trailing newline
            } else {
                String::new() // empty file
            };
            std::fs::write(&p, body.as_bytes()).unwrap();
            paths.push(p);
        }

        let (seq_buf, seq_lines) = load_corpus_single_sequential(&paths).unwrap();
        let (par_buf, par_lines, _, _) = load_corpus_single_parallel(&paths).unwrap();
        assert_eq!(par_buf, seq_buf);
        assert_eq!(par_lines, seq_lines);

        let files: Vec<(PathBuf, Vec<u8>)> = paths
            .iter()
            .map(|p| (p.clone(), std::fs::read(p).unwrap()))
            .collect();
        let seq_shards = partition_files_balanced(&files, 2);
        let (par_shards, shard_lines, _, _) = load_corpus_shards_parallel(&paths, 2).unwrap();
        assert_eq!(par_shards, seq_shards);
        assert_eq!(shard_lines, seq_lines);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
