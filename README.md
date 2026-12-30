# gpurustc

**GPU-accelerated Rust compiler & CUDA x86-64 codegen backend.**

![gpurustc v1.1.0 — CPU vs 1× GPU vs 2× GPU Benchmarks](docs/benchmarks_v1_1.png)

## Why `gpurustc`? What It Gives You

Rust compilation is notoriously CPU-bound: LLVM spends most of its time sequentially lowering, optimizing, and emitting machine code function-by-function across a handful of CPU cores. Meanwhile, modern NVIDIA GPUs sit idle during builds with **thousands of CUDA cores** and **hundreds of GB/s of VRAM bandwidth**.

`gpurustc` puts your GPU to work on the massively parallel parts of Rust compilation:

- **800×–2,003× faster codegen throughput on massive function sets:** compiles, optimizes, and compacts **900,000 LOC (100,000 functions → 11.20 MB of compacted native x86-64 machine code) in `15.41 ms` (`58.42M LOC/s`)** across `2× RTX 3090` (and **`4.50M LOC` / 500K funcs in `81.30 ms` vs `2,970.55 ms` CPU**, **`36.5×` vs CPU**; `20K` funcs in **`4.33 ms`**, **`854.8×` faster than `rustc -O3`** and **`2,002.6×` faster than `rustc -O0`** — cold-cache, `CUDA_CACHE_DISABLE=1`).
- **Multi-GPU & instant codebase lexing (`170.64M LOC/s`, `5.58 GB/s`):** generic zero-project-tuning DFA monoid scanner that scales automatically across multiple NVIDIA GPUs (`--gpus auto|all|0,1`), scanning **9 real Rust mega-repositories (9,188 files, 3.34M LOC, 109.21 MB)** in **`19.57 ms`** (**`55.0×` faster than AMD Ryzen 9 7950X CPU** `1,076.02 ms`, **`1.62×` vs 1 GPU**), and [`astral-sh/ruff`](https://github.com/astral-sh/ruff) (884K LOC) in **`6.02 ms`** (`146.79M LOC/s`, **`49.0×` vs CPU**).
- **Faster debug-tier execution than `rustc -O0`:** GPU-side loop-weighted register allocation (11 Win64 / 9 SysV physical registers) + MIR optimizer produces native x86-64 that runs **1.45×–2.77× faster than `rustc -O0`** on crypto (`sha256_mix`) and video (`dct_sad_4x4`) kernels — while compiling in milliseconds.
- **Works on ANY NVIDIA GPU (single or multi-GPU):** ships a single universal fatbin (`sm_75` Turing through `sm_120` Blackwell + embedded `compute_75` PTX fallback) loaded dynamically via `nvcuda.dll` / `libcuda.so.1` with zero CUDA Toolkit runtime dependency.
- **Works with ANY installed Rust version:** plugs into `cargo` via `RUSTC_WRAPPER=gpurustc` (`stable`, `beta`, `nightly`, `1.85`..`1.100+`) without fragile `rustc_driver` internal ABI coupling, with automatic crate-hash GPU routing across multiple cards and fallback to `rustc` for unsupported functions.
- **Byte-for-byte & runtime execution verification built in:** `--backend verify` checks GPU lexing and every emitted x86-64 machine instruction byte-for-byte against the CPU oracle, and `--verify-exec` executes sampled JIT-compiled functions from **every GPU shard** against the CPU reference (`8/8 PASS`, plus `fib(20) == 6765` on every GPU in `doctor`).

> **Current status (`v1.1.0`):** Cross-platform (Windows x64 + Linux x64) **Multi-GPU** 100% VRAM-resident GPU compiler & `rustc --emit=mir` CUDA codegen backend. Built to be **100% universal** — zero project-specific hacks: generic DFA monoid lexer, flat MIR importer, universal `sm_75..sm_120` fatbin, and `RUSTC_WRAPPER` working on any Rust repo and any Rust version. Full VRAM pipeline (`k_find_fn_spans_ordered` → `k_parse_fns_gpu` → `k_optimize_mir_gpu` → `k_mir_to_x86_64_small` → `k_compact_code_*`), `GpuCompilerPool` (`--gpus auto|all|0,1`, `GPURUSTC_GPUS`), `--verify-exec` runtime parity verification, `i64`/`u64`/`i32`/`u32`/`u16`/`u8`/`bool`, IEEE-754 `f64`/`f32`, SROA structs/tuples/`Option<T>`/`Result<T, E>`/`Poll<T>`/`NonZero<T>`/`Range<T>`/enums, zero-sized closure combinator inlining, `&[u8]`/`&[u32]`/`&[i64]`/`&str` slices, real `rustc` COFF (`.obj`) & ELF64 (`.o`) linking, `gpurustc doctor`, `gpurustc cargo-stats`, and `gpurustc bench --compare-rustc`. Tested end-to-end on **9 real GitHub repositories** (`cargo exit=0`): offloads **628 funcs** across 76/247 crates in `astral-sh/ruff`, **393 funcs** across 38/112 crates in `nushell`, **260 funcs** across 35/93 crates in `rust-analyzer`, **167 funcs** across 6/20 crates in `bevy_math` (`glam`: 146 funcs), **41 funcs** in `ripgrep`, **35 funcs** in `tokio --features full`, **26 funcs** in `regex`, and **12 funcs** in `hashbrown`. Full wave-by-wave progression: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Verified Cold-Cache Benchmarks (`1×` / `2×` RTX 3090 vs AMD Ryzen 9 7950X, `v1.1.0`)

Measured live in separate fresh processes (`110` files cleared from `NVIDIA\ComputeCache`, `CUDA_CACHE_DISABLE=1`, `CARGO_INCREMENTAL=0`, **GPU executed before CPU**) on **`1×` and `2×` NVIDIA GeForce RTX 3090** vs **`AMD Ryzen 9 7950X (16C/32T)`** (`rustc 1.100.1`, `nushell` pinned to `rustc 1.99.1`) and Linux x64 (`rustc 1.85.1`):

| Workload | Size | `CPU` (`Ryzen 9 7950X`) | `1× RTX 3090` | `2× RTX 3090` | Speedup / Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **Scale compile (20K funcs, 100% VRAM E2E)** | 180K LOC (3.25 MB) | `88.95 ms` (`2.02M`) | **`4.64 ms`** (`38.79M`) | **`4.33 ms`** (`41.55M`) | **`797.7×`/`854.8×` vs `rustc -O3`** (`3,701.37 ms`), **`1,868.7×`/`2,002.6×` vs `-O0`** (`8,671.20 ms`); `8/8 PASS` |
| **Scale compile (100K funcs, 100% VRAM E2E)** | 900K LOC (16.29 MB) | `450.15 ms` (`2.00M`) | `23.08 ms` (`39.00M`) | **`15.41 ms`** (**`58.42M`**) | **`29.2×` vs CPU**, **`1.50×`** `2G/1G`; `11.20 MB` compacted x86-64; `8/8 PASS` |
| **Scale compile (500K funcs, 100% VRAM E2E)** | 4.50M LOC (81.88 MB) | `2,970.55 ms` (`1.51M`) | `118.96 ms` (`37.83M`) | **`81.30 ms`** (**`55.35M`**) | **`36.5×` vs CPU**, **`1.46×`** `2G/1G`; `56.00 MB` compacted x86-64; `8/8 PASS` |
| **Mega 9× real corpus (all 9 repos)** | 9,188 files, 3.34M LOC | `1,076.02 ms` (`3.10M`) | `31.68 ms` (`105.40M`) | **`19.57 ms`** (**`170.64M`**) | **`55.0×` vs CPU**, **`1.62×`** `2G/1G`; `5.58 GB/s`; shard-exact |
| **Real corpus (`astral-sh/ruff`)** | 2,064 files, 884K LOC | `294.76 ms` (`3.00M`) | `9.07 ms` (`97.48M`) | **`6.02 ms`** (**`146.79M`**) | **`49.0×` vs CPU**, **`1.51×`** `2G/1G`; `cargo`: **628 funcs / 76 crates** |
| **Real corpus (`bevy` / `bevy_math`)** | 2,127 files, 777K LOC | `263.62 ms` (`2.95M`) | `8.36 ms` (`92.85M`) | **`5.99 ms`** (**`129.70M`**) | **`44.0×` vs CPU**, **`1.40×`** `2G/1G`; `cargo`: **167 funcs / 6 crates** (`glam`: 146) |
| **Real corpus (`rust-analyzer`)** | 1,521 files, 599K LOC | `166.14 ms` (`3.60M`) | `5.48 ms` (`109.23M`) | **`4.10 ms`** (**`146.15M`**) | **`40.5×` vs CPU**, **`1.34×`** `2G/1G`; `cargo`: **260 funcs / 35 crates** |
| **Real corpus (`nushell`)** | 2,071 files, 593K LOC | `203.94 ms` (`2.91M`) | `6.15 ms` (`96.47M`) | **`4.49 ms`** (**`132.25M`**) | **`45.4×` vs CPU**, **`1.37×`** `2G/1G`; `cargo` (`1.99.1`): **393 funcs / 38 crates** |
| **Real corpus (`tokio`)** | 824 files, 198K LOC | `61.66 ms` (`3.21M`) | `2.32 ms` (`85.36M`) | **`1.88 ms`** (**`105.62M`**) | **`32.8×` vs CPU**, **`1.23×`** `2G/1G`; `--features full`: **35 funcs / 4 crates** |

### Real `rustc --emit=mir` & `cargo` Offload Audits

| Workload | Input | Result | Notes |
| --- | --- | --- | --- |
| **5-project `cargo check` (`exit=0`)** | 1,405 files, 486,691 LOC | `4.78 ms` (`1×`, `101.89M LOC/s`) | Offloaded: **`ripgrep` 41 funcs**, **`tokio --features full` 35 funcs**, **`regex` 26 funcs**, **`hashbrown` 12 funcs**, `serde` 0 (pure generics) |
| **Closure + `f32` + `NonZero`** | `rustc 1.100.1` MIR | **bit-exact GPU verify** | `v10_closure_nonzero_f32(10) = 8` (`NonZeroU64::new.map(\|n\| n.get()*3).unwrap_or(7)` + `f32` + `div_ceil`) |
| **`tokio` `Poll` + `Range`** | `rustc 1.100.1` MIR | **0.66 ms** GPU codegen | `--backend verify` bit-exact `tokio_poll_range_mix(5, 10) = 15`; live `tokio --features full` offloads **35 funcs / 4 crates** |
| **`Option` / `checked_*`** | `rustc 1.100.1` MIR | **bit-exact GPU verify** | `option_checked_mix(10, 5) = 25`; live `ripgrep` offloads **41 funcs** |
| **SROA struct & `f64` SSE2** | `rustc 1.100.1` MIR | **0.62 ms** / **0.91 ms** | `--backend verify` bit-exact `struct Acc` (`389`) and IEEE-754 `f64` (`addsd`/`subsd`/`mulsd`/`divsd`/`ucomisd`) |
| **`sha256_mix` / `dct_sad_4x4`** | `rustc 1.100.1` MIR | **10.16 ms** / **9.57 ms** | Generated x86-64 runs **1.45×** (`sha256_mix`) and **2.77×** (`dct_sad_4x4`) faster than `rustc -O0` |

Also verified on real MIR extracted from `tokio/src/util/bit.rs` (`mask_for`, `unpack`) and `ripgrep` (`grep-printer::is_space`).

---

## Architecture

```text
Rust Source (.rs) ──► [Phase 1: 3-Pass Shared-Memory Blelloch DFA Monoid Lexer (CUDA)]
                           │  O(log N) parallel scan + GPU brace-depth fn-span index
                           ▼
                      [Phase 2: Parallel Frontend / rustc --emit=mir Importer]
                           │  Flat #[repr(C)] MirModule (zero heap pointers)
                           │  + MIR optimizer (const-fold, strength-red, copy-prop, DCE)
                           ▼
                      [Phase 3: Massively Parallel x86-64 Codegen (1 CUDA thread / fn)]
                           │  Loop-weighted regalloc (11 Win64 / 9 SysV regs),
                           │  k_mir_to_x86_64_small (624 B lmem, 0 spills), SSE2 f64
                           ▼
                      Native x86-64 Machine Code ──► COFF (.obj) / ELF64 (.o) / Win64 JIT
```

### Workspace Crates

| Crate | Purpose |
| --- | --- |
| `gpurustc-ir` | `#[repr(C)]` flat VRAM-ready IR (`Token`, `MirModule`, `MirFuncHeader`, `MirInst`, `CodegenResult`). |
| `gpurustc-lexer` | 9-state DFA monoid parallel Rust lexer, `dfa_token_stats`, and CPU reference oracle. |
| `gpurustc-frontend` | Multi-threaded two-pass Rust subset parser & GPU fn-span slice parser lowering to flat MIR. |
| `gpurustc-codegen` | Loop-weighted x86-64 register allocator, MIR optimizer, Win64/SysV emitter (int + SSE2 `f64`), COFF/ELF64 writer, Win64 JIT. |
| `gpurustc-cuda` | Zero-dependency dynamic CUDA Driver API loader (`nvcuda.dll` / `libcuda.so.1`) & fatbin/PTX launcher. |
| `gpurustc-cli` | CLI (`doctor`, `run`, `compile`, `mir-compile`, `corpus`, `bench`) + universal `RUSTC_WRAPPER` mode. |

---

## Quick Start

### 1. Use Prebuilt Release (Windows x64 & Linux x64)

Download `gpurustc-v1.1.0-win64.zip` (Windows) or `gpurustc-v1.1.0-linux-x64.tar.gz` (Linux) from Releases — both include the `gpurustc` binary and universal `sm_75`..`sm_120` `gpurustc_kernels.fatbin`:

```powershell
# Self-diagnostic across ALL detected GPUs (CUDA fatbin, rustc, live fib(20) parity check)
.\gpurustc.exe doctor

# Head-to-head benchmark vs your installed rustc -O0 and rustc -O3
.\gpurustc.exe bench --funcs 20000 --compare-rustc

# Multi-GPU scale benchmark (100,000–500,000 functions, verified runtime execution)
.\gpurustc.exe bench --funcs 100000 --gpus all --verify-exec

# Compile & JIT-execute a Rust file on GPU (verified byte-for-byte vs CPU)
.\gpurustc.exe run examples\fib.rs --fn fib --arg 20 --backend verify

# Compile real rustc --emit=mir on GPU to native x86-64
rustc --crate-type lib --emit=mir -O benchmarks\sha256_mix.rs -o sha256_mix.mir
.\gpurustc.exe mir-compile sha256_mix.mir --fn bench_hash --arg 16 --arg 42 --backend verify

# Lex & analyze a real Rust codebase across multiple GPUs
.\gpurustc.exe corpus path\to\rust-repo --backend gpu --gpus all
```

### 2. Integrate with `cargo` (Any Rust Version)

```powershell
$env:RUSTC_WRAPPER = "C:\path\to\gpurustc.exe"
$env:GPURUSTC_MIR_OFFLOAD = "1"
$env:GPURUSTC_GPUS = "auto"   # optional: auto | all | 0,1
cargo build
```

Set `GPURUSTC_WRAPPER_VERBOSE=1` to inspect per-crate offload diagnostics (writes `<crate>.gpurustc.obj` and `<crate>.gpurustc.json`). Details: [docs/RUSTC_INTEGRATION.md](docs/RUSTC_INTEGRATION.md).

### 3. Build from Source

Requires Rust toolchain (`cargo` / `rustc`) and optionally CUDA Toolkit (`nvcc`) to rebuild the fatbin:

```powershell
# Optional: rebuild universal sm_75..sm_120 + compute_75 PTX fatbin
.\cuda\build_kernels.ps1

# Test & build release binary
cargo test --workspace
cargo build --release --workspace
```

---

## Mirrors

- **GitHub:** https://github.com/danusha2345/gpurustc
- **GitLab:** https://gitlab.com/pipecpriam/gpurustc
- **Forgejo:** https://git.danik2files.ru/danik/gpurustc
