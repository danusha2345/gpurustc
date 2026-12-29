# `rustc` Integration Architecture

`gpurustc` separates compiler integration into two layers so that GPU kernels and CUDA execution remain decoupled from `rustc`'s unstable internal APIs.

---

## Layer 1: Universal `RUSTC_WRAPPER=gpurustc` (Recommended, Version-Independent)

Works with **any** installed `rustc` toolchain (`stable`, `beta`, `nightly`, `1.75`..`1.100+`) with **zero `rustc_driver` ABI lock-in**.

### How It Works

1. **Auto-detection**: When Cargo is configured with `RUSTC_WRAPPER=gpurustc.exe`, Cargo invokes:
   ```text
   gpurustc.exe <path-to-rustc> <rustc-args...>
   ```
   `gpurustc` detects that `argv[1]`'s filename is `rustc` / `rustc.exe` (or is invoked explicitly via `gpurustc wrap <rustc> <args...>`) and switches into wrapper mode.
2. **100% transparent pass-through**: `gpurustc` spawns the real `<rustc>` with all `<rustc-args...>` and inherited stdio, returning `<rustc>`'s exact exit code. `cargo check`, `cargo build`, `cargo test`, proc-macros, and `build.rs` scripts succeed unchanged on any crate and any Rust version.
3. **Optional MIR offload (`GPURUSTC_MIR_OFFLOAD=1`)**:
   - When `GPURUSTC_MIR_OFFLOAD=1` is set and the invocation compiles a `.rs` crate (skipping `--version`, `--print`, Cargo's `___` probe, and `build_script_*`), `gpurustc` runs a shadow `<rustc> --emit=mir -o <temp.mir>` (stripping conflicting `--emit`, `-o`, `--out-dir`, `--json`, and `--error-format` flags).
   - Eligible scalar functions are imported via `mir_import::parse_rustc_mir`, optimized with `optimize_mir_module`, and lowered to x86-64 machine code on GPU (or CPU fallback).
   - For every crate with at least one offloaded function, `gpurustc` emits two sidecar artifacts into `--out-dir` (or `GPURUSTC_OFFLOAD_DIR` if set, falling back to the OS temp directory):
     1. `<crate_name>.gpurustc.obj` (Win64 COFF on Windows) or `<crate_name>.gpurustc.o` (ELF64 on Unix) containing the compiled x86-64 machine code for all offloaded functions.
     2. `<crate_name>.gpurustc.json` manifest describing the offloaded crate and compiled functions.
   - A single summary line is logged to stderr without interfering with Cargo's JSON diagnostics or exit code:
     ```text
     [gpurustc-wrapper] crate=<name> rustc=<ver> offloaded=<N> funcs (<B> B x86-64 on <GPU/CPU>) -> <out_dir>/<crate_name>.gpurustc.obj
     ```

### Sidecar Offload Artifacts (`.gpurustc.obj` / `.gpurustc.json`)

Each offloaded crate produces a standard linkable object file (`COFF` on Windows, `ELF64` on Unix) alongside a machine-readable JSON manifest:

```json
{
  "crate_name": "my_crate",
  "rustc_version": "1.86.0",
  "backend": "GPU (NVIDIA GeForce RTX ...)",
  "offloaded_funcs": 4,
  "total_text_bytes": 384,
  "mir_parse_ms": 0.412,
  "codegen_ms": 0.185,
  "obj_path": "target\\debug\\deps\\my_crate.gpurustc.obj",
  "func_names": [
    "add",
    "fib",
    "gcd",
    "sum_range"
  ]
}
```

### Self-Diagnostics (`gpurustc doctor`)

Run `gpurustc doctor` before enabling `RUSTC_WRAPPER` to verify your toolchain, CUDA GPU / kernel binary, and live compiler parity:

```powershell
gpurustc doctor
```

`gpurustc doctor` checks:
- `gpurustc` version, host OS/architecture, and target ABI (`Win64 COFF` or `SysV ELF64`).
- Installed `rustc --version` and `cargo --version`.
- Presence and size of `gpurustc_kernels.fatbin` / `gpurustc_kernels.ptx`.
- CUDA Driver API / NVIDIA GPU detection (or clear CPU fallback status).
- Live end-to-end self-test compiling `fib(20)` (verifying bit-exact GPU vs CPU x86-64 parity when a GPU is active, and JIT-executing `fib(20) == 6765` on Windows x64).
- Prints ready-to-paste PowerShell and Bash `RUSTC_WRAPPER` setup snippets.

### Usage

**PowerShell (Windows):**
```powershell
# Transparent pass-through (any stable/beta/nightly rustc)
$env:RUSTC_WRAPPER = "G:\gpurustc\target\release\gpurustc.exe"
cargo check

# With GPU MIR offload enabled
$env:GPURUSTC_MIR_OFFLOAD = "1"
$env:GPURUSTC_BACKEND = "auto"   # auto | gpu | cpu | verify
cargo check --manifest-path G:\gpurustc\crates\gpurustc-ir\Cargo.toml
```

**Explicit subcommand:**
```powershell
gpurustc wrap rustc --crate-type lib src/lib.rs
```

### Environment Variables

| Variable | Values | Description |
|---|---|---|
| `RUSTC_WRAPPER` | Path to `gpurustc.exe` | Enables Cargo wrapper mode automatically. |
| `GPURUSTC_MIR_OFFLOAD` | `1` / `true` / `yes` | Enables shadow `--emit=mir` + GPU/CPU x86-64 offload and `.gpurustc.obj`/`.json` emission. |
| `GPURUSTC_OFFLOAD_DIR` | Directory path | Overrides `--out-dir` as the destination for `<crate_name>.gpurustc.{obj,o}` and `<crate_name>.gpurustc.json`. |
| `GPURUSTC_BACKEND` | `auto` (default), `gpu`, `cpu`, `verify` | Selects codegen backend during MIR offload. |
| `GPURUSTC_KERNEL_PATH` | Path to `.fatbin` or `.ptx` | Overrides kernel binary discovery when running outside the repo root. |

---

## Layer 2: Optional Nightly `-Z codegen-backend=gpurustc_backend`

For direct in-process replacement of LLVM codegen on nightly toolchains, a thin `rustc_codegen_ssa` shim can sit above the stable boundary:

```text
rustc (nightly) -Z codegen-backend=gpurustc_backend
   │
   ▼  (thin nightly-only Rust shim: translates rustc_middle::mir -> MirModule)
gpurustc-ir  (stable repr(C) MirFuncHeader / MirInst / CodegenResult)
   │
   ▼  (stable C-ABI boundary — zero rustc_driver dependency)
gpurustc-cuda  (dynamic nvcuda.dll / libcuda.so.1 loader)
   │
   ▼
cuda/gpurustc_kernels.fatbin  (universal SASS + PTX fallback)
```

### Why This Split Matters

- **Zero kernel/runtime churn**: Only the thin `rustc_codegen_ssa` shim is tied to a specific nightly `rustc` ABI; `gpurustc-ir`, `gpurustc-codegen`, `gpurustc-cuda`, and the precompiled `.fatbin` never break across Rust releases.
- **Graceful fallback**: Functions outside the GPU scalar subset can be delegated to LLVM/Cranelift per-CGU while hot scalar functions compile in parallel on CUDA cores.
- **Stable users stay unblocked**: Developers on `stable` or `beta` continue using Layer 1 (`RUSTC_WRAPPER=gpurustc`) with identical MIR import and GPU x86-64 codegen.
