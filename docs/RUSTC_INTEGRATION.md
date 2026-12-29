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

### Real Linker Integration (`-C link-arg=<crate>.gpurustc.obj` & `GPURUSTC_LINK_OBJ`)

`gpurustc` emits standard Win64 COFF (`.gpurustc.obj`) and SysV ELF64 (`.gpurustc.o`) object files whose external symbol names match Rust's `#[unsafe(no_mangle)] pub extern "C" fn` ABI directly. You can link them into any native Rust binary with `rustc` in two ways:

1. **Direct `-C link-arg` with `rustc`**:
   ```powershell
   # 1. Emit MIR from a kernel library crate
   rustc --edition=2024 --crate-type lib --emit=mir -C opt-level=0 math_kernel.rs -o math_kernel.mir

   # 2. Compile MIR to a native Win64 COFF .obj (or use RUSTC_WRAPPER + GPURUSTC_MIR_OFFLOAD=1)
   #    -> produces math_kernel.gpurustc.obj exporting `gpu_fib` and `gpu_dot_step`

   # 3. Link math_kernel.gpurustc.obj directly into a Rust binary declaring `unsafe extern "C"`
   rustc --edition=2024 main.rs -C link-arg=math_kernel.gpurustc.obj -o main.exe
   .\main.exe
   ```

2. **Opt-in automatic link injection via `GPURUSTC_LINK_OBJ` in `RUSTC_WRAPPER`**:
   - `GPURUSTC_LINK_OBJ=1` (or `true`/`yes`): When `gpurustc` wraps a linking `rustc` invocation (`bin`, `cdylib`, `dylib`, or `--test` with `link` emitted — skipping `--version`, `--print`, `cargo check` metadata-only builds, `rlib`/`lib` archives, and `build_script_*`), it scans `GPURUSTC_OFFLOAD_DIR` (or `--out-dir`) for sidecar `*.gpurustc.obj` / `*.gpurustc.o` files (excluding the current crate's own object file) and injects `-C link-arg=<path>` automatically.
   - `GPURUSTC_LINK_OBJ=<path>[;<path>...]`: Explicitly injects the listed `.obj`/`.o` path(s) via `-C link-arg=<path>` on linking invocations.

   ```powershell
   $env:RUSTC_WRAPPER = "G:\gpurustc\target\release\gpurustc.exe"
   $env:GPURUSTC_OFFLOAD_DIR = "G:\out\gpurustc"
   $env:GPURUSTC_LINK_OBJ = "1"
   rustc --edition=2024 main.rs -o main.exe
   ```

### Multi-Crate Workspace Profiling (`GPURUSTC_SUMMARY_LOG`)

Set `GPURUSTC_SUMMARY_LOG=<path>` during a multi-crate `cargo build` or `cargo check` to append one compact NDJSON record per compiled crate (including crates with 0 offloaded functions) for workspace-wide profiling:

```powershell
$env:RUSTC_WRAPPER = "G:\gpurustc\target\release\gpurustc.exe"
$env:GPURUSTC_MIR_OFFLOAD = "1"
$env:GPURUSTC_SUMMARY_LOG = "G:\gpurustc\target\gpurustc_summary.ndjson"
$env:GPURUSTC_WRAPPER_VERBOSE = "1"   # optional: also print NDJSON summaries & link-obj logs to stderr
cargo check --workspace
```

Each line in `gpurustc_summary.ndjson` contains the crate name, `rustc` version, backend, offloaded function count, `.text` size, `.obj` size, and parse/codegen timings:

```json
{"crate":"math_kernel","rustc":"1.86.0","backend":"GPU (NVIDIA GeForce RTX ...)","offloaded_funcs":2,"text_bytes":164,"obj_bytes":412,"mir_parse_ms":0.250,"codegen_ms":0.125,"compile_ms":0.375,"obj_path":"target\\debug\\deps\\math_kernel.gpurustc.obj"}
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
| `GPURUSTC_LINK_OBJ` | `1` / `true` / `yes` or `<path>[;<path>...]` | Opt-in link-time `.obj`/`.o` injection via `-C link-arg=<path>` on linking invocations (`bin`, `cdylib`, `dylib`, `--test`). |
| `GPURUSTC_OFFLOAD_DIR` | Directory path | Overrides `--out-dir` as the destination for `<crate_name>.gpurustc.{obj,o}` and `<crate_name>.gpurustc.json` (and search dir for `GPURUSTC_LINK_OBJ=1`). |
| `GPURUSTC_SUMMARY_LOG` | File path (`.ndjson`) | Appends one NDJSON summary line per compiled crate (`offloaded_funcs`, `text_bytes`, `obj_bytes`, `mir_parse_ms`, `codegen_ms`, `compile_ms`, `obj_path`). |
| `GPURUSTC_WRAPPER_VERBOSE` | `1` / `true` / `yes` | Prints concise NDJSON summaries and injected `link-obj` object paths to stderr. |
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
