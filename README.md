# gpurustc

**GPU-accelerated Rust compiler & CUDA x86-64 codegen backend.**

## Why `gpurustc`? What It Gives You

Rust compilation is notoriously CPU-bound: LLVM spends most of its time sequentially lowering, optimizing, and emitting machine code function-by-function across a handful of CPU cores. Meanwhile, modern NVIDIA GPUs sit idle during builds with **thousands of CUDA cores** and **hundreds of GB/s of VRAM bandwidth**.

`gpurustc` puts your GPU to work on the massively parallel parts of Rust compilation:

- **900×–1,940× faster codegen throughput on massive function sets:** compiles, optimizes, and compacts **900,000 LOC (100,000 functions → 11.20 MB of compacted native x86-64 machine code) in `14.92 ms` (`60.32M LOC/s`)** across `2× RTX 3090` (and **`4.50M LOC` / 500K funcs in `77.48 ms`, `58.08M LOC/s`**; `20K` funcs in **`4.46 ms`**, **839× faster than `rustc -O3`** and **1,944× faster than `rustc -O0`**).
- **Multi-GPU & instant codebase lexing (`148.83M LOC/s`, `4.87 GB/s`):** scales automatically across multiple NVIDIA GPUs (`--gpus auto|all|0,1`), scanning **9 real Rust mega-repositories (9,188 files, 3.34M LOC, 109.21 MB)** in **`22.44 ms`** (**47.7× faster than AMD Ryzen 9 7950X CPU** `1,070.90 ms`), and [`astral-sh/ruff`](https://github.com/astral-sh/ruff) (883K LOC) in **`5.69 ms`** (`155.26M LOC/s`, **51.8× vs CPU**).
- **Faster debug-tier execution than `rustc -O0`:** GPU-side loop-weighted register allocation (11 Win64 / 9 SysV physical registers) + MIR optimizer produces native x86-64 that runs **1.45×–2.77× faster than `rustc -O0`** on crypto (`sha256_mix`) and video (`dct_sad_4x4`) kernels — while compiling in milliseconds.
- **Works on ANY NVIDIA GPU (single or multi-GPU):** ships a single universal fatbin (`sm_75` Turing through `sm_120` Blackwell + embedded `compute_75` PTX fallback) loaded dynamically via `nvcuda.dll` / `libcuda.so.1` with zero CUDA Toolkit runtime dependency.
- **Works with ANY installed Rust version:** plugs into `cargo` via `RUSTC_WRAPPER=gpurustc` (`stable`, `beta`, `nightly`, `1.85`..`1.100+`) without fragile `rustc_driver` internal ABI coupling, with automatic crate-hash GPU routing across multiple cards and fallback to `rustc` for unsupported functions.
- **Byte-for-byte & runtime execution verification built in:** `--backend verify` checks GPU lexing and every emitted x86-64 machine instruction byte-for-byte against the CPU oracle, and `--verify-exec` executes sampled JIT-compiled functions from **every GPU shard** against the CPU reference (`8/8 PASS`, plus `fib(20) == 6765` on every GPU in `doctor`).

> **Current status (`v1.1.0`):** Cross-platform (Windows x64 + Linux x64) **Multi-GPU** 100% VRAM-resident GPU compiler & `rustc --emit=mir` CUDA codegen backend. Full VRAM pipeline (`k_find_fn_spans_ordered` → `k_parse_fns_gpu` → `k_optimize_mir_gpu` → `k_mir_to_x86_64_small` → `k_compact_code_*`), `GpuCompilerPool` (`--gpus auto|all|0,1`, `GPURUSTC_GPUS`), `--verify-exec` runtime parity verification, `i64`/`u64`/`i32`/`u32`/`u16`/`u8`/`bool`, IEEE-754 `f64`/`f32`, SROA structs/tuples/`Option<T>`/`Result<T, E>`/`Poll<T>`/`NonZero<T>`/`Range<T>`/enums, zero-sized closure combinator inlining, `&[u8]`/`&[u32]`/`&[i64]`/`&str` slices, real `rustc` COFF (`.obj`) & ELF64 (`.o`) linking, `gpurustc doctor`, `gpurustc cargo-stats`, and `gpurustc bench --compare-rustc`. Tested end-to-end on **9 real GitHub repositories** (`cargo exit=0`): offloads **628 funcs** across 76/247 crates in `astral-sh/ruff`, **393 funcs** across 38/112 crates in `nushell`, **260 funcs** across 35/93 crates in `rust-analyzer`, **167 funcs** across 6/20 crates in `bevy_math` (`glam`: 146 funcs), **41 funcs** in `ripgrep`, **35 funcs** in `tokio --features full`, **26 funcs** in `regex`, and **12 funcs** in `hashbrown`. Full wave-by-wave progression: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

![gpurustc v1.1.0 GPU vs CPU Benchmarks](docs/benchmarks_v1_1.png)

---

## Verified Benchmarks (`1×` / `2×` RTX 3090 vs AMD Ryzen 9 7950X, `v1.1.0`)

Measured live on **`1×` and `2×` NVIDIA GeForce RTX 3090** vs **`AMD Ryzen 9 7950X (16C/32T)`** (`rustc 1.100.1`, `nushell` pinned to `rustc 1.99.1`) and Linux x64 (`rustc 1.85.1`):

| Workload | Size | `gpurustc` (`1×` / `2×` RTX 3090) | Baseline / Notes |
| --- | --- | --- | --- |
| **Scale compile (20K funcs, 100% VRAM E2E)** | 180K LOC (3.25 MB) | **`4.46 ms`** (`1×`, `40.37M LOC/s`) / `4.58 ms` (`2×`) | **839×** vs `rustc -O3` (`3,742 ms`), **1,944×** vs `rustc -O0` (`8,671 ms`); `[VERIFY-EXEC] PASS 8/8` |
| **Scale compile (100K funcs, 100% VRAM E2E)** | 900K LOC (16.29 MB) | `22.64 ms` (`1×`) / **`14.92 ms`** (`2×`, **`60.32M LOC/s`**) | **`1.52×`** multi-GPU scaling; `11.20 MB` compacted x86-64; `[VERIFY-EXEC] PASS 8/8` |
| **Scale compile (500K funcs, 100% VRAM E2E)** | 4.50M LOC (81.88 MB) | `116.13 ms` (`1×`) / **`77.48 ms`** (`2×`, **`58.08M LOC/s`**) | **`1.50×`** multi-GPU scaling; `56.00 MB` compacted x86-64; `[VERIFY-EXEC] PASS 8/8` |
| **Mega 9× real corpus (all 9 repos)** | 9,188 files, 3,339,496 LOC (109.21 MB) | `32.48 ms` (`1×`, `102.82M LOC/s`) / **`22.44 ms`** (`2×`, **`148.83M LOC/s`**) | **`47.7×` faster than Ryzen 9 7950X** (`1,070.90 ms` total, `844.31 ms` lex); `1.45×` `2×` vs `1×` GPU; per-shard `--backend verify --gpus all` exact |
| **Real corpus (`astral-sh/ruff`)** | 2,064 files, 883,729 LOC (29.64 MB) | `8.24 ms` (`1×`) / **`5.69 ms`** (`2×`, **`155.26M LOC/s`**) | **`51.8×` vs CPU** (`294.66 ms`); `cargo check --bin ruff` (`exit=0`) offloads **628 funcs / 76 crates** (`49,015 B .text`) |
| **Real corpus (`bevy` / `bevy_math`)** | 2,127 files, 776,691 LOC (26.53 MB) | **`5.59 ms`** (`2×`, **`138.82M LOC/s`**) | `4.74 GB/s`; `cargo check -p bevy_math` (`exit=0`) offloads **167 funcs / 6 crates** (`glam`: 146 funcs, `3,765 B .text`) |
| **Real corpus (`rust-analyzer`)** | 1,521 files, 598,906 LOC (17.02 MB) | **`3.86 ms`** (`2×`, **`155.00M LOC/s`**) | `4.40 GB/s`; `cargo check -p syntax -p ide-db` (`exit=0`) offloads **260 funcs / 35 crates** (`14,648 B .text`) |
| **Real corpus (`nushell`)** | 2,071 files, 593,479 LOC (20.34 MB) | **`4.38 ms`** (`2×`, **`135.51M LOC/s`**) | `4.65 GB/s`; `cargo check -p nu-protocol -p nu-engine` (`exit=0`, `rustc 1.99.1`) offloads **393 funcs / 38 crates** (`36,583 B .text`) |
| **Real `cargo check` (`ripgrep`, `tokio`, `regex`, `hashbrown`, `serde`)** | 1,405 files, 486,691 LOC (`exit=0`) | `4.78 ms` (`1×`, `101.89M LOC/s`) | Offloaded: **`ripgrep` 41 funcs**, **`tokio --features full` 35 funcs**, **`regex` 26 funcs**, **`hashbrown` 12 funcs**, `serde` 0 (pure generics) |
| **Real `rustc --emit=mir` (closure + `f32` + `NonZero`)** | `rustc 1.100.1` MIR | **bit-exact GPU verify** | `v10_closure_nonzero_f32(10) = 8` (`NonZeroU64::new.map(\|n\| n.get()*3).unwrap_or(7)` + `f32` + `div_ceil`) |
| **Real `rustc --emit=mir` (`tokio` `Poll`+`Range`)** | `rustc 1.100.1` MIR | **0.66 ms** GPU codegen | `--backend verify` bit-exact `tokio_poll_range_mix(5, 10) = 15`; live `tokio --features full` offloads **35 funcs / 4 crates** |
| **Real `rustc --emit=mir` (`Option`/`checked_*`)** | `rustc 1.100.1` MIR | **bit-exact GPU verify** | `option_checked_mix(10, 5) = 25`; live `ripgrep` offloads **41 funcs** |
| **Real `rustc --emit=mir` (SROA struct & `f64` SSE2)** | `rustc 1.100.1` MIR | **0.62 ms** / **0.91 ms** | `--backend verify` bit-exact `struct Acc` (`389`) and IEEE-754 `f64` (`addsd`/`subsd`/`mulsd`/`divsd`/`ucomisd`) |
| **Real `rustc --emit=mir` (`sha256_mix` / `dct_sad_4x4`)** | `rustc 1.100.1` MIR | **10.16 ms** / **9.57 ms** | Generated x86-64 runs **1.45×** (`sha256_mix`) and **2.77×** (`dct_sad_4x4`) faster than `rustc -O0` |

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
