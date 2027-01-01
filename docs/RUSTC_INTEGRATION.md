# `rustc` Integration Architecture

`gpurustc` separates compiler integration into two layers so that GPU kernels and NVIDIA CUDA / AMD HIP execution remain decoupled from `rustc`'s unstable internal APIs.

---

## Layer 1: Universal `RUSTC_WRAPPER=gpurustc` (Recommended, Version-Independent)

Works with **any** installed `rustc` toolchain (`stable`, `beta`, `nightly`, `1.75`..`1.101+`) with **zero `rustc_driver` ABI lock-in**.

### How It Works

1. **Auto-detection**: When Cargo is configured with `RUSTC_WRAPPER=gpurustc.exe`, Cargo invokes:
   ```text
   gpurustc.exe <path-to-rustc> <rustc-args...>
   ```
   `gpurustc` detects that `argv[1]`'s filename is `rustc` / `rustc.exe` (or is invoked explicitly via `gpurustc wrap <rustc> <args...>`) and switches into wrapper mode.
2. **100% transparent pass-through**: `gpurustc` spawns the real `<rustc>` with all `<rustc-args...>` and inherited stdio, returning `<rustc>`'s exact exit code. `cargo check`, `cargo build`, `cargo test`, proc-macros, and `build.rs` scripts succeed unchanged on any crate and any Rust version.
3. **Optional MIR offload (`GPURUSTC_MIR_OFFLOAD=1`)**:
   - When `GPURUSTC_MIR_OFFLOAD=1` is set and the invocation compiles a `.rs` crate (skipping `--version`, `--print`, Cargo's `___` probe, and `build_script_*`), `gpurustc` runs a shadow `<rustc> --emit=mir -o <temp.mir>` (stripping conflicting `--emit`, `-o`, `--out-dir`, `--json`, and `--error-format` flags).
   - Eligible scalar functions are imported via `mir_import::parse_rustc_mir`, optimized with `optimize_mir_module_with_level` (`GPURUSTC_OPT_LEVEL=0|1|2|s`), and lowered to native machine code on GPU (or CPU fallback) matching the invocation's `--target` (`win64`, `sysv`, `riscv32imac-unknown-none-elf`, or `thumbv7em-none-eabihf`).
   - For every crate with at least one offloaded function, `gpurustc` emits two sidecar artifacts into `--out-dir` (or `GPURUSTC_OFFLOAD_DIR` if set, falling back to the OS temp directory):
     1. `<crate_name>.gpurustc.obj` (Win64 COFF on Windows) or `<crate_name>.gpurustc.o` (ELF64 on Unix, or per-function `.text.<fn>` ELF32 `.o` for `riscv32imac` / `thumbv7em` embedded targets with `R_RISCV_JAL` / `R_ARM_THM_CALL` relocations for `rust-lld --gc-sections`, `EF_RISCV_RVC` / Thumb LSB `st_value | 1`, and `.ARM.attributes` / `.riscv.attributes`) containing the compiled machine code for all offloaded functions.
     2. `<crate_name>.gpurustc.json` manifest describing the offloaded crate and compiled functions.
   - A single summary line is logged to stderr without interfering with Cargo's JSON diagnostics or exit code:
     ```text
     [gpurustc-wrapper] crate=<name> rustc=<ver> offloaded=<N> funcs (<B> B <target> on <GPU/CPU>) -> <out_dir>/<crate_name>.gpurustc.<obj|o>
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

Run `gpurustc doctor` before enabling `RUSTC_WRAPPER` to verify your toolchain, NVIDIA CUDA / AMD HIP GPUs, kernel binaries, and live compiler parity:

```bash
gpurustc doctor
```

`gpurustc doctor` checks:
- `gpurustc` version, host OS/architecture, target ABI (`Win64 COFF` or `SysV ELF64`), and live `Host RAM:` free/total + adaptive pinned DMA budget (`ram_budget.rs`).
- Installed `rustc --version` and `cargo --version`.
- Presence and size of NVIDIA CUDA (`gpurustc_kernels.fatbin` / `.ptx`) and AMD HIP (`gpurustc_kernels.hsaco`) kernel modules.
- Dynamic NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`) & AMD HIP/ROCm (`amdhip64*.dll` / `libamdhip64.so`) multi-GPU detection (or clear CPU fallback status).
- Live end-to-end self-test compiling `fib(20)` across **every detected GPU** (verifying bit-exact GPU vs CPU x86-64 parity, and JIT-executing `fib(20) == 6765` on both **Windows x64** and **Linux x64 SysV W^X JIT**).
- Prints ready-to-paste PowerShell and Bash `RUSTC_WRAPPER` setup snippets.

### Usage

**PowerShell (Windows):**
```powershell
# Transparent pass-through (any stable/beta/nightly rustc)
$env:RUSTC_WRAPPER = "C:\path\to\gpurustc.exe"
cargo check

# With GPU MIR offload enabled (NVIDIA CUDA or AMD HIP)
$env:GPURUSTC_MIR_OFFLOAD = "1"
$env:GPURUSTC_BACKEND = "auto"       # auto | gpu | cpu | verify
$env:GPURUSTC_GPU_BACKEND = "auto"   # auto | cuda | hip
$env:GPURUSTC_GPUS = "auto"          # auto | all | 0,1
cargo check
```

**Bash (Linux x64 — NVIDIA CUDA or AMD ROCm/HIP):**
```bash
export RUSTC_WRAPPER="/path/to/gpurustc"
export GPURUSTC_MIR_OFFLOAD=1
export GPURUSTC_GPU_BACKEND=auto     # auto | cuda | hip
export GPURUSTC_GPUS=auto            # auto | all | 0,1
cargo check
```

**Explicit subcommand:**
```bash
gpurustc wrap rustc --crate-type lib src/lib.rs
```

### Warm Persistent GPU Daemon & Adaptive RAM LRU Cache (`Wave 5B`)

To eliminate per-crate CUDA/HIP driver initialization (`cuInit` + `.fatbin`/`.hsaco` load) across multi-crate `cargo build` graphs, start the background daemon once:

```bash
# Start detached daemon (on Windows uses CreateProcessW with bInheritHandles=FALSE)
gpurustc daemon start --background --gpus all --gpu-backend auto --idle-secs 600

# Check live backend, GPU count, cache entries, hits/misses, and memory usage
gpurustc daemon status

# Stop gracefully
gpurustc daemon stop
```

`RUSTC_WRAPPER` connects automatically via loopback TCP (`127.0.0.1:0` with a random 64-bit token in `gpurustc_daemon.addr`) when `GPURUSTC_DAEMON=auto` (default if running) or auto-spawns it when `GPURUSTC_DAEMON=1`. Repeated functions (or whole modules when `Op::Call` is present) are served directly from an adaptive LRU RAM cache keyed by **`hash(MIR + TargetAbi + opt_level)`** (`min(10% free RAM, 2 GiB)`, auto-evicting when free RAM drops below `15%`), compacting `.gpurustc.obj` **5.9× smaller** (16-byte `0xCC` alignment) with **100% symbol-by-symbol byte parity** (`1,200/1,200` syms verified). Parallel `rustc` invocations write `GPURUSTC_SUMMARY_LOG` NDJSON lines atomically (`write_all` per line) to avoid interleaving.

### Environment Variables

| Variable | Values | Description |
|---|---|---|
| `RUSTC_WRAPPER` | Path to `gpurustc` / `gpurustc.exe` | Enables Cargo wrapper mode automatically. |
| `GPURUSTC_MIR_OFFLOAD` | `1` / `true` / `yes` | Enables shadow `--emit=mir` + GPU/CPU x86-64 offload and `.gpurustc.{obj,o}`/`.json` emission. |
| `GPURUSTC_LINK_OBJ` | `1` / `true` / `yes` or `<path>[;<path>...]` | Opt-in link-time `.obj`/`.o` injection via `-C link-arg=<path>` on linking invocations (`bin`, `cdylib`, `dylib`, `--test`). |
| `GPURUSTC_OFFLOAD_DIR` | Directory path | Overrides `--out-dir` as the destination for `<crate_name>.gpurustc.{obj,o}` and `<crate_name>.gpurustc.json` (and search dir for `GPURUSTC_LINK_OBJ=1`). |
| `GPURUSTC_SUMMARY_LOG` | File path (`.ndjson`) | Appends one NDJSON summary line per compiled crate (`offloaded_funcs`, `text_bytes`, `obj_bytes`, `mir_parse_ms`, `codegen_ms`, `compile_ms`, `obj_path`). |
| `GPURUSTC_WRAPPER_VERBOSE` | `1` / `true` / `yes` | Prints concise NDJSON summaries and injected `link-obj` object paths to stderr. |
| `GPURUSTC_OPT_LEVEL` | `0`, `1` (default), `2`, `s` | MIR optimization tier (`-O2` adds leaf inlining, pow2 `Div`/`Rem`, `Rotr32`, CSE/GVN, CFG simplify, MMIO-safe LICM; `-Os` / `s` enables size-driven MCU codegen with RVC/Thumb-1, zero-spill leaf regalloc, no LICM, `≤ 4`-inst inlining, `compact_vregs`, and per-function `.text.<fn>` ELF32 sections for `rust-lld --gc-sections`). |
| `GPURUSTC_BACKEND` | `auto` (default), `gpu`, `cuda`, `hip`, `cpu`, `verify` | Selects codegen backend during MIR offload. |
| `GPURUSTC_GPU_BACKEND` | `auto` (default), `cuda`, `hip` | Selects preferred GPU vendor for `auto`/`gpu`/`verify` and `RUSTC_WRAPPER`. |
| `GPURUSTC_GPUS` | `auto`, `all`, `0`, `0,1` | Selects GPU devices for multi-GPU crate-hash routing and parallel compilation. |
| `GPURUSTC_KERNEL_PATH` | Path to `.fatbin` or `.ptx` | Overrides NVIDIA CUDA kernel binary discovery when running outside the repo root. |
| `GPURUSTC_HIP_KERNEL_PATH` | Path to `.hsaco` | Overrides AMD HIP/ROCm kernel binary discovery. |
| `GPURUSTC_CHUNK_MB` | `24` (HIP default), `12` (CUDA `> 24 MiB`), `0` (CUDA `≤ 24 MiB`) | Function-boundary chunk size in MiB for VRAM scratch & L2/TLB reuse. |
| `GPURUSTC_RAM_BUDGET_MB` | `auto` (default) or integer MiB | Adaptive per-GPU pinned host RAM cap (`15%` of free RAM, up to `2 GiB` total / `1 GiB` per GPU). |
| `GPURUSTC_PINNED_HOST` | `1` / `0` (default `1` on HIP, `0` on CUDA) | Enables cached pinned host staging (`hipHostMalloc` / `cuMemHostAlloc`). |
| `GPURUSTC_HOST_REGISTER` | `0` (default), `1` | Opt-in zero-copy `cuMemHostRegister_v2` / `hipHostRegister`. |
| `GPURUSTC_PIPELINE` | `0` (default), `1` | Opt-in 2-stream double-buffered chunk overlap. |
| `GPURUSTC_DAEMON` | `auto` (default), `1`, `0` | Use warm persistent daemon (`auto` if running, `1` auto-spawns, `0` bypasses). |
| `GPURUSTC_CACHE_RAM_MB` | `auto` (default) or integer MiB | Daemon adaptive LRU RAM cache cap (`min(10% free RAM, 2 GiB)`). |
| `GPURUSTC_CPU_THRESHOLD_FUNCS` | `8` (CUDA), `16` (HIP), `0` (off) | Route tiny uncached modules directly to CPU in RAM inside daemon. |
| `GPURUSTC_PROFILE` | `0`, `1` | Prints per-stage `alloc`/`h2d`/`lex_k`/`cg_k`/`d2h` timings. |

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
gpurustc-cuda  (dynamic NVIDIA nvcuda/libcuda + AMD amdhip64/libamdhip64 loader)
   │
   ▼
cuda/gpurustc_kernels.fatbin (NVIDIA sm_75..sm_120) / gpurustc_kernels.hsaco (AMD HIP)
```

### Measured Hybrid Speed & Amdahl Floor (Layer 1 vs Layer 2)

On `N=1,000` `#![no_std]` MCU functions (Wave 8), Layer 1 (`rustc --emit=mir + gpurustc -Os + rust-lld`) completes in **`458.4 ms`** (`riscv32imac`, **`1.83×` vs `rustc -Os` `840.1 ms`**, `1.10×–1.21×` vs `-O0`) and **`477.8 ms`** (`thumbv7em`, **`1.69×` vs `rustc -Os` `809.6 ms`**, `1.03×–1.20×` vs `-O0`). Because **`~81–82%`** (`372.1–392.3 ms`) is spent inside stock `rustc --emit=mir`, Amdahl's Law caps Layer 1 end-to-end speedups around **`~1.7×–2.3×`** even when `2× RTX 3090` cold codegen takes **`11.2–12.2 ms`** (`mir_parse=52.5–52.8 ms`). Layer 2 (`-Z codegen-backend`) avoids text MIR serialization entirely, opening `~2×–4×` speedup headroom on LLVM-heavy `-Os`/`-O2` crates.

### Why This Split Matters

- **Zero kernel/runtime churn**: Only the thin `rustc_codegen_ssa` shim is tied to a specific nightly `rustc` ABI; `gpurustc-ir`, `gpurustc-codegen`, `gpurustc-cuda`, and the precompiled `.fatbin` never break across Rust releases.
- **Graceful fallback**: Functions outside the GPU scalar subset can be delegated to LLVM/Cranelift per-CGU while hot scalar functions compile in parallel on CUDA cores.
- **Stable users stay unblocked**: Developers on `stable` or `beta` continue using Layer 1 (`RUSTC_WRAPPER=gpurustc`) with identical MIR import and GPU x86-64 codegen.
