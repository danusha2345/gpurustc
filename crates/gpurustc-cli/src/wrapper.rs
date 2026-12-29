//! Universal version-independent `RUSTC_WRAPPER` mode for `gpurustc`.
//!
//! Works with **any** installed `rustc` version (`stable`, `beta`, `nightly`,
//! `1.75`..`1.100+`) with zero `rustc_driver` ABI lock-in:
//!
//! - When Cargo invokes `RUSTC_WRAPPER=gpurustc.exe`, Cargo passes:
//!   `gpurustc.exe <path-to-rustc> <rustc-args...>`
//! - `gpurustc` transparently executes `<path-to-rustc> <rustc-args...>` with
//!   inherited stdio and propagates its exact exit code so `cargo build`,
//!   `cargo check`, and `cargo test` always succeed.
//! - When `GPURUSTC_MIR_OFFLOAD=1` is set and the invocation compiles a real
//!   `.rs` crate (not `--version`, `--print`, or a build script), `gpurustc`
//!   also runs a shadow `<rustc> --emit=mir -o <temp.mir>`, imports eligible
//!   functions via `mir_import`, optimizes MIR, runs GPU/CPU x86-64 codegen,
//!   writes `<crate_name>.gpurustc.obj` (COFF on Windows) or `.gpurustc.o`
//!   (ELF64 on Unix) plus a `<crate_name>.gpurustc.json` manifest, and logs a
//!   single summary line to stderr without breaking Cargo's JSON diagnostics or
//!   exit code.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use gpurustc_codegen::{optimize_mir_module, write_coff_x64, write_elf64_x86_64};
use gpurustc_ir::TargetAbi;

use crate::{codegen_mir_module, mir_import};

/// Returns `true` if `arg` points to a `rustc` executable (`rustc` or `rustc.exe`).
pub fn is_rustc_binary(arg: &str) -> bool {
    let p = Path::new(arg);
    match p.file_name().and_then(|n| n.to_str()) {
        Some(name) => {
            name.eq_ignore_ascii_case("rustc") || name.eq_ignore_ascii_case("rustc.exe")
        }
        None => false,
    }
}

/// Returns `true` if `GPURUSTC_MIR_OFFLOAD` is enabled (`1`, `true`, or `yes`).
fn mir_offload_enabled() -> bool {
    match std::env::var("GPURUSTC_MIR_OFFLOAD") {
        Ok(val) => {
            let v = val.trim();
            v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
        }
        Err(_) => false,
    }
}

/// Extract the crate name from `rustc` arguments (`--crate-name <name>` or
/// `--crate-name=<name>`), falling back to the `.rs` input file stem.
pub fn extract_crate_name(rustc_args: &[String]) -> String {
    let mut i = 0;
    while i < rustc_args.len() {
        let a = &rustc_args[i];
        if a == "--crate-name" && i + 1 < rustc_args.len() {
            return rustc_args[i + 1].clone();
        }
        if let Some(rest) = a.strip_prefix("--crate-name=") {
            return rest.to_string();
        }
        i += 1;
    }
    for a in rustc_args {
        if !a.starts_with('-') && a.ends_with(".rs") {
            if let Some(stem) = Path::new(a).file_stem().and_then(|s| s.to_str()) {
                return stem.to_string();
            }
        }
    }
    "unknown".to_string()
}

/// Decide whether this `rustc` invocation is compiling a regular `.rs` crate
/// eligible for shadow MIR offload (excluding `--version`, `--print`, Cargo's
/// `___` probe, and build scripts).
pub fn should_offload_mir(rustc_args: &[String]) -> bool {
    let mut has_rs_input = false;
    let mut rs_is_build_rs = false;
    let mut crate_name: Option<&str> = None;

    let mut i = 0;
    while i < rustc_args.len() {
        let a = rustc_args[i].as_str();
        if a == "--version"
            || a == "-V"
            || a == "-vV"
            || a == "--help"
            || a == "-h"
            || a == "--print"
            || a.starts_with("--print=")
        {
            return false;
        }
        if a == "--crate-name" && i + 1 < rustc_args.len() {
            crate_name = Some(rustc_args[i + 1].as_str());
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("--crate-name=") {
            crate_name = Some(rest);
            i += 1;
            continue;
        }
        if !a.starts_with('-') && a.ends_with(".rs") {
            has_rs_input = true;
            if Path::new(a)
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.eq_ignore_ascii_case("build.rs"))
                .unwrap_or(false)
            {
                rs_is_build_rs = true;
            }
        }
        i += 1;
    }

    if !has_rs_input {
        return false;
    }

    if let Some(name) = crate_name {
        if name == "___"
            || name.starts_with("build_script_")
            || name.starts_with("build-script-")
        {
            return false;
        }
    } else if rs_is_build_rs {
        return false;
    }

    true
}

/// Build the argument list for a shadow `<rustc> --emit=mir -o <mir_out>`
/// invocation, stripping conflicting `--emit`, `-o`, `--out-dir`, `--json`, and
/// `--error-format` flags from the original Cargo/rustc command line.
pub fn build_mir_emit_args(rustc_args: &[String], mir_out: &Path) -> Vec<String> {
    let mut out = Vec::with_capacity(rustc_args.len() + 3);
    let mut i = 0;
    while i < rustc_args.len() {
        let a = rustc_args[i].as_str();
        if a == "--emit" || a == "-o" || a == "--out-dir" || a == "--json" || a == "--error-format"
        {
            i += 2;
            continue;
        }
        if a.starts_with("--emit=")
            || a.starts_with("--out-dir=")
            || a.starts_with("--json=")
            || a.starts_with("--error-format=")
            || (a.starts_with("-o") && a.len() > 2)
        {
            i += 1;
            continue;
        }
        out.push(rustc_args[i].clone());
        i += 1;
    }
    out.push("--emit=mir".to_string());
    out.push("-o".to_string());
    out.push(mir_out.to_string_lossy().into_owned());
    out
}

/// Parse the short version string from `rustc --version` output
/// (e.g. `"rustc 1.86.0 (05f9846f8 2025-03-31)\n"` -> `"1.86.0"`).
pub fn parse_rustc_version_short(version_stdout: &str) -> String {
    let first_line = version_stdout.lines().next().unwrap_or("").trim();
    let mut parts = first_line.split_whitespace();
    match (parts.next(), parts.next()) {
        (Some("rustc"), Some(ver)) => ver.to_string(),
        (Some(tok), _) => tok.to_string(),
        _ => "unknown".to_string(),
    }
}

fn query_rustc_version(rustc_path: &str) -> String {
    match Command::new(rustc_path)
        .arg("--version")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        Ok(out) if out.status.success() => {
            let s = String::from_utf8_lossy(&out.stdout);
            parse_rustc_version_short(&s)
        }
        _ => "unknown".to_string(),
    }
}

fn sanitize_filename(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "unknown".to_string()
    } else {
        s
    }
}

fn temp_mir_path(crate_name: &str) -> PathBuf {
    let pid = std::process::id();
    let safe_name = sanitize_filename(crate_name);
    std::env::temp_dir().join(format!("gpurustc_wrap_{safe_name}_{pid}.mir"))
}

/// Extract `--out-dir <DIR>` or `--out-dir=<DIR>` from `rustc` arguments.
/// If specified multiple times, the last value wins (matching `rustc`).
pub fn extract_out_dir(rustc_args: &[String]) -> Option<PathBuf> {
    let mut found: Option<PathBuf> = None;
    let mut i = 0;
    while i < rustc_args.len() {
        let a = rustc_args[i].as_str();
        if a == "--out-dir" && i + 1 < rustc_args.len() {
            found = Some(PathBuf::from(&rustc_args[i + 1]));
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("--out-dir=") {
            if !rest.is_empty() {
                found = Some(PathBuf::from(rest));
            }
            i += 1;
            continue;
        }
        i += 1;
    }
    found
}

/// Resolve the directory where `.gpurustc.obj`/`.o` and `.gpurustc.json`
/// offload artifacts are written:
/// 1. `GPURUSTC_OFFLOAD_DIR` override (if `Some` and non-empty),
/// 2. `--out-dir` from `rustc_args`,
/// 3. `std::env::temp_dir()` fallback.
pub fn resolve_offload_dir(rustc_args: &[String], env_override: Option<&str>) -> PathBuf {
    if let Some(dir) = env_override {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    extract_out_dir(rustc_args).unwrap_or_else(std::env::temp_dir)
}

/// Escape a string for safe embedding inside a JSON string literal.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Metadata written to `<out_dir>/<crate_name>.gpurustc.json`.
pub struct OffloadManifest<'a> {
    pub crate_name: &'a str,
    pub rustc_version: &'a str,
    pub backend: &'a str,
    pub offloaded_funcs: usize,
    pub total_text_bytes: usize,
    pub mir_parse_ms: f64,
    pub codegen_ms: f64,
    pub obj_path: &'a str,
    pub func_names: &'a [String],
}

/// Format an `OffloadManifest` as clean, indented JSON (zero external crates).
pub fn format_offload_manifest(m: &OffloadManifest<'_>) -> String {
    let mir_parse_ms = if m.mir_parse_ms.is_finite() {
        m.mir_parse_ms
    } else {
        0.0
    };
    let codegen_ms = if m.codegen_ms.is_finite() {
        m.codegen_ms
    } else {
        0.0
    };

    let mut out = String::with_capacity(256 + m.func_names.len() * 24);
    out.push_str("{\n");
    out.push_str(&format!(
        "  \"crate_name\": \"{}\",\n",
        json_escape(m.crate_name)
    ));
    out.push_str(&format!(
        "  \"rustc_version\": \"{}\",\n",
        json_escape(m.rustc_version)
    ));
    out.push_str(&format!(
        "  \"backend\": \"{}\",\n",
        json_escape(m.backend)
    ));
    out.push_str(&format!("  \"offloaded_funcs\": {},\n", m.offloaded_funcs));
    out.push_str(&format!(
        "  \"total_text_bytes\": {},\n",
        m.total_text_bytes
    ));
    out.push_str(&format!("  \"mir_parse_ms\": {:.3},\n", mir_parse_ms));
    out.push_str(&format!("  \"codegen_ms\": {:.3},\n", codegen_ms));
    out.push_str(&format!(
        "  \"obj_path\": \"{}\",\n",
        json_escape(m.obj_path)
    ));
    if m.func_names.is_empty() {
        out.push_str("  \"func_names\": []\n");
    } else {
        out.push_str("  \"func_names\": [\n");
        for (idx, name) in m.func_names.iter().enumerate() {
            let comma = if idx + 1 < m.func_names.len() { "," } else { "" };
            out.push_str(&format!("    \"{}\"{comma}\n", json_escape(name)));
        }
        out.push_str("  ]\n");
    }
    out.push_str("}\n");
    out
}

/// Run the shadow MIR emit + `mir_import` + MIR optimization + GPU/CPU x86-64
/// codegen, writing `<crate_name>.gpurustc.{obj,o}` and
/// `<crate_name>.gpurustc.json`. Never fails the host Cargo build.
fn try_offload_mir(rustc_path: &str, rustc_args: &[String]) {
    let crate_name = extract_crate_name(rustc_args);
    let rustc_ver = query_rustc_version(rustc_path);
    let mir_path = temp_mir_path(&crate_name);
    let mir_args = build_mir_emit_args(rustc_args, &mir_path);

    let shadow_ok = Command::new(rustc_path)
        .args(&mir_args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !shadow_ok || !mir_path.exists() {
        let _ = std::fs::remove_file(&mir_path);
        return;
    }

    let mir_text = match std::fs::read_to_string(&mir_path) {
        Ok(t) => t,
        Err(_) => {
            let _ = std::fs::remove_file(&mir_path);
            return;
        }
    };
    let _ = std::fs::remove_file(&mir_path);

    let backend = std::env::var("GPURUSTC_BACKEND").unwrap_or_else(|_| "auto".to_string());
    let t_parse = Instant::now();
    let mut module = match mir_import::parse_rustc_mir(&mir_text) {
        Ok(m) if !m.funcs.is_empty() => m,
        _ => {
            eprintln!(
                "[gpurustc-wrapper] crate={crate_name} rustc={rustc_ver} offloaded=0 funcs (0 B x86-64 on {backend})"
            );
            return;
        }
    };

    optimize_mir_module(&mut module);
    let mir_parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

    let abi = TargetAbi::host_default();
    match codegen_mir_module(&module, &backend, abi) {
        Ok((res, label, cg_ms)) => {
            let mut offloaded_names = Vec::new();
            let mut code_bytes = 0usize;
            for (i, meta) in res.metas.iter().enumerate() {
                if meta.status == 0 {
                    if let Some(name) = res.func_names.get(i) {
                        offloaded_names.push(name.clone());
                    }
                    code_bytes += meta.code_len as usize;
                }
            }
            let offloaded = offloaded_names.len();
            let target_tag = if label.starts_with("GPU") {
                label
            } else {
                "CPU".to_string()
            };

            if offloaded > 0 {
                let env_dir = std::env::var("GPURUSTC_OFFLOAD_DIR").ok();
                let out_dir = resolve_offload_dir(rustc_args, env_dir.as_deref());
                let _ = std::fs::create_dir_all(&out_dir);

                let safe_crate = sanitize_filename(&crate_name);
                let (obj_bytes, obj_ext) = match abi {
                    TargetAbi::Win64 => (write_coff_x64(&res), "gpurustc.obj"),
                    TargetAbi::SysV => (write_elf64_x86_64(&res), "gpurustc.o"),
                };
                let obj_path = out_dir.join(format!("{safe_crate}.{obj_ext}"));
                let json_path = out_dir.join(format!("{safe_crate}.gpurustc.json"));
                let obj_path_str = obj_path.to_string_lossy().into_owned();

                let manifest = OffloadManifest {
                    crate_name: &crate_name,
                    rustc_version: &rustc_ver,
                    backend: &target_tag,
                    offloaded_funcs: offloaded,
                    total_text_bytes: code_bytes,
                    mir_parse_ms,
                    codegen_ms: cg_ms,
                    obj_path: &obj_path_str,
                    func_names: &offloaded_names,
                };
                let json_text = format_offload_manifest(&manifest);

                let obj_ok = std::fs::write(&obj_path, &obj_bytes).is_ok();
                let json_ok = std::fs::write(&json_path, json_text.as_bytes()).is_ok();

                if obj_ok && json_ok {
                    eprintln!(
                        "[gpurustc-wrapper] crate={crate_name} rustc={rustc_ver} offloaded={offloaded} funcs ({code_bytes} B x86-64 on {target_tag}) -> {}",
                        obj_path.display()
                    );
                } else {
                    eprintln!(
                        "[gpurustc-wrapper] crate={crate_name} rustc={rustc_ver} offloaded={offloaded} funcs ({code_bytes} B x86-64 on {target_tag}) [warn: failed to write offload artifacts in {}]",
                        out_dir.display()
                    );
                }
            } else {
                eprintln!(
                    "[gpurustc-wrapper] crate={crate_name} rustc={rustc_ver} offloaded=0 funcs (0 B x86-64 on {target_tag})"
                );
            }
        }
        Err(_) => {
            // Never break Cargo's build on offload errors.
        }
    }
}

/// Execute `rustc_path` transparently with `rustc_args`, optionally running
/// GPU/CPU MIR offload when `GPURUSTC_MIR_OFFLOAD=1`. Returns `rustc`'s exit code.
pub fn run_wrapper(rustc_path: &str, rustc_args: &[String]) -> i32 {
    let status = match Command::new(rustc_path)
        .args(rustc_args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
    {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[gpurustc-wrapper] ERROR: failed to spawn '{rustc_path}': {e}");
            return 1;
        }
    };

    let code = status.code().unwrap_or(1);
    if status.success() && mir_offload_enabled() && should_offload_mir(rustc_args) {
        try_offload_mir(rustc_path, rustc_args);
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_rustc_binaries_across_platforms() {
        assert!(is_rustc_binary("rustc"));
        assert!(is_rustc_binary("rustc.exe"));
        assert!(is_rustc_binary("RUSTC.EXE"));
        assert!(is_rustc_binary(r"C:\Users\dev\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin\rustc.exe"));
        assert!(is_rustc_binary("/home/dev/.rustup/toolchains/nightly/bin/rustc"));

        assert!(!is_rustc_binary("compile"));
        assert!(!is_rustc_binary("corpus"));
        assert!(!is_rustc_binary("bench"));
        assert!(!is_rustc_binary("wrap"));
        assert!(!is_rustc_binary("gpurustc.exe"));
        assert!(!is_rustc_binary("rustc-wrapper"));
    }

    #[test]
    fn filters_non_crate_and_build_script_invocations() {
        let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();

        assert!(!should_offload_mir(&s(&["--version"])));
        assert!(!should_offload_mir(&s(&["-vV"])));
        assert!(!should_offload_mir(&s(&["--print=cfg", "src/lib.rs"])));
        assert!(!should_offload_mir(&s(&["--print", "file-names", "--crate-name", "___", "src/lib.rs"])));
        assert!(!should_offload_mir(&s(&["--crate-name", "build_script_build", "build.rs"])));
        assert!(!should_offload_mir(&s(&["--crate-name=build_script_main", "build.rs"])));
        assert!(!should_offload_mir(&s(&["build.rs"])));
        assert!(!should_offload_mir(&s(&["--crate-name", "foo"])));

        assert!(should_offload_mir(&s(&[
            "--crate-name",
            "gpurustc_ir",
            "--edition=2024",
            "crates/gpurustc-ir/src/lib.rs",
            "--emit=dep-info,metadata",
        ])));
    }

    #[test]
    fn strips_conflicting_emit_and_output_flags() {
        let orig: Vec<String> = [
            "--crate-name",
            "demo",
            "src/lib.rs",
            "--error-format=json",
            "--json=diagnostic-rendered-ansi,artifacts",
            "--emit=dep-info,metadata,link",
            "--out-dir",
            r"G:\gpurustc\target\debug\deps",
            "-o",
            "old.rlib",
            "-L",
            "dependency=deps",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();

        let mir_out = Path::new(r"C:\Temp\demo.mir");
        let built = build_mir_emit_args(&orig, mir_out);
        assert!(built.contains(&"--crate-name".to_string()));
        assert!(built.contains(&"src/lib.rs".to_string()));
        assert!(built.contains(&"-L".to_string()));
        assert!(built.contains(&"dependency=deps".to_string()));
        assert!(!built.iter().any(|a| a.starts_with("--error-format")));
        assert!(!built.iter().any(|a| a.starts_with("--json")));
        assert!(!built.iter().any(|a| a.starts_with("--out-dir")));
        assert!(!built.iter().any(|a| a == "old.rlib"));
        assert_eq!(built[built.len() - 3], "--emit=mir");
        assert_eq!(built[built.len() - 2], "-o");
        assert_eq!(built[built.len() - 1], r"C:\Temp\demo.mir");
    }

    #[test]
    fn extracts_crate_name_and_rustc_version() {
        let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(
            extract_crate_name(&s(&["--crate-name", "my_crate", "src/lib.rs"])),
            "my_crate"
        );
        assert_eq!(
            extract_crate_name(&s(&["--crate-name=my_crate2", "src/lib.rs"])),
            "my_crate2"
        );
        assert_eq!(extract_crate_name(&s(&["src/foo.rs"])), "foo");

        assert_eq!(
            parse_rustc_version_short("rustc 1.86.0 (05f9846f8 2025-03-31)\n"),
            "1.86.0"
        );
        assert_eq!(
            parse_rustc_version_short("rustc 1.90.0-nightly (abc123 2026-01-01)"),
            "1.90.0-nightly"
        );
    }

    #[test]
    fn parses_out_dir_and_resolves_offload_dir() {
        let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();

        assert_eq!(
            extract_out_dir(&s(&["--crate-name", "demo", "--out-dir", r"G:\build\deps"])),
            Some(PathBuf::from(r"G:\build\deps"))
        );
        assert_eq!(
            extract_out_dir(&s(&["--out-dir=/tmp/cargo/deps", "src/lib.rs"])),
            Some(PathBuf::from("/tmp/cargo/deps"))
        );
        // Last --out-dir wins
        assert_eq!(
            extract_out_dir(&s(&["--out-dir", "first", "--out-dir=second"])),
            Some(PathBuf::from("second"))
        );
        assert_eq!(extract_out_dir(&s(&["src/lib.rs"])), None);

        // GPURUSTC_OFFLOAD_DIR override takes precedence over --out-dir
        assert_eq!(
            resolve_offload_dir(
                &s(&["--out-dir", r"G:\build\deps"]),
                Some(r"G:\custom_offload")
            ),
            PathBuf::from(r"G:\custom_offload")
        );
        // Whitespace-only env override falls back to --out-dir
        assert_eq!(
            resolve_offload_dir(&s(&["--out-dir", r"G:\build\deps"]), Some("   ")),
            PathBuf::from(r"G:\build\deps")
        );
        // Missing --out-dir and no env override falls back to temp_dir()
        assert_eq!(
            resolve_offload_dir(&s(&["src/lib.rs"]), None),
            std::env::temp_dir()
        );
    }

    #[test]
    fn formats_valid_json_offload_manifest() {
        let funcs = vec!["fib".to_string(), "math::add\"quote\"".to_string()];
        let manifest = OffloadManifest {
            crate_name: "demo_crate",
            rustc_version: "1.86.0",
            backend: "GPU (NVIDIA GeForce RTX 4090)",
            offloaded_funcs: 2,
            total_text_bytes: 196,
            mir_parse_ms: 0.4125,
            codegen_ms: 0.1851,
            obj_path: r"G:\gpurustc\target\debug\deps\demo_crate.gpurustc.obj",
            func_names: &funcs,
        };
        let json = format_offload_manifest(&manifest);
        assert!(json.starts_with("{\n"));
        assert!(json.ends_with("}\n"));
        assert!(json.contains("\"crate_name\": \"demo_crate\","));
        assert!(json.contains("\"rustc_version\": \"1.86.0\","));
        assert!(json.contains("\"backend\": \"GPU (NVIDIA GeForce RTX 4090)\","));
        assert!(json.contains("\"offloaded_funcs\": 2,"));
        assert!(json.contains("\"total_text_bytes\": 196,"));
        assert!(json.contains("\"mir_parse_ms\": 0.412,") || json.contains("\"mir_parse_ms\": 0.413,"));
        assert!(json.contains("\"codegen_ms\": 0.185,"));
        assert!(json.contains(
            r#""obj_path": "G:\\gpurustc\\target\\debug\\deps\\demo_crate.gpurustc.obj","#
        ));
        assert!(json.contains("\"fib\","));
        assert!(json.contains(r#""math::add\"quote\"""#));

        // Empty func_names renders as []
        let empty = OffloadManifest {
            crate_name: "empty",
            rustc_version: "1.86.0",
            backend: "CPU",
            offloaded_funcs: 0,
            total_text_bytes: 0,
            mir_parse_ms: f64::NAN,
            codegen_ms: f64::INFINITY,
            obj_path: "/tmp/empty.gpurustc.o",
            func_names: &[],
        };
        let empty_json = format_offload_manifest(&empty);
        assert!(empty_json.contains("\"mir_parse_ms\": 0.000,"));
        assert!(empty_json.contains("\"codegen_ms\": 0.000,"));
        assert!(empty_json.contains("\"func_names\": []"));
    }
}
