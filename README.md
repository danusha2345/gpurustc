# gpurustc

**GPU-accelerated Rust compiler & CUDA x86-64 codegen backend.**

## Why `gpurustc`? What It Gives You

Rust compilation is notoriously CPU-bound: LLVM spends most of its time sequentially lowering, optimizing, and emitting machine code function-by-function across a handful of CPU cores. Meanwhile, modern NVIDIA GPUs sit idle during builds with **thousands of CUDA cores** and **hundreds of GB/s of VRAM bandwidth**.

`gpurustc` puts your GPU to work on the massively parallel parts of Rust compilation:

- **780×–1,800× faster codegen throughput on massive function sets:** compiles, optimizes, and compacts **900,000 LOC (100,000 functions → 11.2 MB of compacted native x86-64 machine code) in `21.64 ms` (`41.60M LOC/s`)** 100% inside GPU VRAM on an RTX 3090 — **786× faster than `rustc -O3`** and **1,821× faster than `rustc -O0`** on 20K functions (`4.76 ms`).
- **Instant codebase lexing & analysis (`107.2M LOC/s`, `3.60 GB/s`):** scans massive real-world Rust repositories like [`astral-sh/ruff`](https://github.com/astral-sh/ruff) (2,058 files, **883,242 LOC**, 29.62 MB) in **`8.24 ms`** directly in VRAM — **35.8× faster than CPU** (`294.66 ms`), 100% byte-for-byte verified.
- **Faster debug-tier execution than `rustc -O0`:** GPU-side loop-weighted register allocation (11 Win64 / 9 SysV physical registers) + MIR optimizer produces native x86-64 that runs **1.45×–2.77× faster than `rustc -O0`** on crypto (`sha256_mix`) and video (`dct_sad_4x4`) kernels — while compiling in milliseconds.
- **Works on ANY NVIDIA GPU:** ships a single universal fatbin (`sm_75` Turing through `sm_120` Blackwell + embedded `compute_75` PTX fallback) loaded dynamically via `nvcuda.dll` / `libcuda.so.1` with zero CUDA Toolkit runtime dependency.
- **Works with ANY installed Rust version:** plugs into `cargo` via `RUSTC_WRAPPER=gpurustc` (`stable`, `beta`, `nightly`, `1.75`..`1.100+`) without fragile `rustc_driver` internal ABI coupling, with automatic fallback to `rustc` for unsupported functions.
- **Bit-exact verification built in:** `--backend verify` checks GPU lexing and every emitted x86-64 machine instruction byte-for-byte against the CPU reference oracle.

> **Current status (`v1.0.0`):** Cross-platform (Windows x64 + Linux x64) 100% VRAM-resident GPU compiler & `rustc --emit=mir` CUDA codegen backend. Full VRAM pipeline (`k_find_fn_spans_ordered` → `k_parse_fns_gpu` → `k_optimize_mir_gpu` → `k_mir_to_x86_64_small` → `k_compact_code_*`), `i64`/`u64`/`i32`/`u32`/`u16`/`u8`/`bool`, IEEE-754 `f64`/`f32`, SROA structs/tuples/`Option<T>`/`Result<T, E>`/`Poll<T>`/`NonZero<T>`/`Range<T>`/enums, zero-sized closure combinator inlining (`Option::map`, `and_then`, `unwrap_or_else`, `is_some_and`, `Result::map`), `&[u8]`/`&[u32]`/`&[i64]`/`&str` slices, real `rustc` COFF (`.obj`) & ELF64 (`.o`) linking, `gpurustc doctor`, `gpurustc cargo-stats`, and `gpurustc bench --compare-rustc`. Tested end-to-end on real GitHub projects (`cargo exit=0`): offloads **628 real functions across 76/247 crates (`49.0 KB .text`)** in `astral-sh/ruff`, **41 funcs** in `ripgrep`, **35 funcs** in `tokio --features full`, **26 funcs** in `regex`, and **12 funcs** in `hashbrown`. Full wave-by-wave progression: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Verified Benchmarks (RTX 3090, `v1.0.0`)

Measured live on NVIDIA GeForce RTX 3090 vs `rustc 1.100.1` (AMD EPYC 64-core host) and Linux x64 (`rustc 1.85.1`):

| Workload | Size | `gpurustc` (RTX 3090) | Baseline / Notes |
| --- | --- | --- | --- |
| **Scale compile (20K funcs, 100% VRAM E2E)** | 180K LOC (3.25 MB) | **4.76 ms** (`37.81M LOC/s`) | **786.1×** faster than `rustc -O3` (`3,742 ms`), **1,821.3×** faster than `rustc -O0` (`8,671 ms`); `2.24 MB` compacted x86-64 |
| **Scale compile (100K funcs, 100% VRAM E2E)** | 900K LOC (16.29 MB) | **21.64 ms** (`41.60M LOC/s`, `752.9 MB/s`) | `11.20 MB` compacted x86-64 (**8.3× less PCIe D2H** vs `92.8 MB`); `lex+spans 5.59 ms` (**161M LOC/s**), `parse+opt+codegen+compact 16.05 ms`, 0 CUDA spills |
| **Real corpus (`astral-sh/ruff`)** | 2,058 files, 883,242 LOC (29.62 MB) | **8.24 ms** (`107.21M LOC/s`, `3.60 GB/s`) | **35.8× faster than CPU** (`294.66 ms`); `--backend verify` 100% byte-for-byte across 31.06M bytes; `cargo check --bin ruff` (`exit=0`) offloads **628 funcs across 76/247 crates** (`49,015 B .text` in `585 ms`) |
| **Real 5-project corpus (`tokio`+`regex`+`ripgrep`+`serde`+`hashbrown`)** | 1,405 files, 486,691 LOC (15.68 MB) | **4.78 ms** (`101.89M LOC/s`, `3.28 GB/s`) | 3-pass Blelloch DFA + VRAM token/keyword stats (zero `states` D2H); every project 100% `--backend verify` bit-exact |
| **Real `cargo check` (`ripgrep`, `tokio`, `regex`, `hashbrown`)** | 4 workspaces (`exit=0`) | `RUSTC_WRAPPER` | Offloaded: **`ripgrep` 41 funcs** (`5,089 B`), **`tokio --features full` 35 funcs** (`1,469 B`), **`regex` 26 funcs** (`2,384 B`), **`hashbrown` 12 funcs** (`592 B`) |
| **Real `rustc --emit=mir` (closure + `f32` + `NonZero`)** | `rustc 1.100.1` MIR | **bit-exact GPU verify** | `v10_closure_nonzero_f32(10) = 8` (`NonZeroU64::new.map(\|n\| n.get()*3).unwrap_or(7)` + `f32` + `div_ceil`) |
| **Real `rustc --emit=mir` (`tokio` `Poll`+`Range`)** | `rustc 1.100.1` MIR | **0.66 ms** GPU codegen | `--backend verify` bit-exact `tokio_poll_range_mix(5, 10) = 15`; live `cargo build -p tokio --features full` offloads **35 funcs** across **4 crates** (`tokio`, `bytes`, `socket2`, `mio`) |
| **Real `rustc --emit=mir` (`Option`/`checked_*`)** | `rustc 1.100.1` MIR | **bit-exact GPU verify** | `option_checked_mix(10, 5) = 25`; live `ripgrep` `cargo check` offloads **37 funcs** (`4,106 B .text`, +37% funcs / +57% `.text`) |
| **Real `rustc --emit=mir` (SROA struct)** | `rustc 1.100.1` MIR | **0.62 ms** GPU codegen | `--backend verify` bit-exact `struct Acc` state machine (`sroa_state_machine(16)=389`) |
| **Real `rustc --emit=mir` (`f64` SSE2)** | `rustc 1.100.1` MIR | **0.91 ms** GPU codegen | `--backend verify` bit-exact IEEE-754 `f64` (`addsd`/`subsd`/`mulsd`/`divsd`/`ucomisd` NaN-safe) |
| **Real `rustc --emit=mir` (`sha256_mix`)** | `rustc 1.100.1` MIR | **10.16 ms** GPU codegen | `--backend verify` bit-exact; generated code runs **1.45× faster than `rustc -O0`** (`4.95 ms` vs `7.17 ms`) |
| **Real `rustc --emit=mir` (`dct_sad_4x4`)** | `rustc 1.100.1` MIR | **9.57 ms** GPU codegen | `--backend verify` bit-exact; generated code runs **2.77× faster than `rustc -O0`** (`1.32 ms` vs `3.65 ms`) |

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

Download `gpurustc-v1.0.0-win64.zip` (Windows) or `gpurustc-v1.0.0-linux-x64.tar.gz` (Linux) from Releases — both include the `gpurustc` binary and universal `sm_75`..`sm_120` `gpurustc_kernels.fatbin`:

```powershell
# Self-diagnostic (GPU, CUDA fatbin, rustc, live fib(20) parity check)
.\gpurustc.exe doctor

# Head-to-head benchmark vs your installed rustc -O0 and rustc -O3
.\gpurustc.exe bench --funcs 20000 --compare-rustc

# Compile & JIT-execute a Rust file on GPU (verified byte-for-byte vs CPU)
.\gpurustc.exe run examples\fib.rs --fn fib --arg 20 --backend verify

# Compile real rustc --emit=mir on GPU to native x86-64
rustc --crate-type lib --emit=mir -O benchmarks\sha256_mix.rs -o sha256_mix.mir
.\gpurustc.exe mir-compile sha256_mix.mir --fn bench_hash --arg 16 --arg 42 --backend verify

# Lex & analyze a real Rust codebase on GPU
.\gpurustc.exe corpus path\to\rust-repo --backend gpu

# Scale benchmark (100,000 functions / 900K LOC)
.\gpurustc.exe bench --funcs 100000 --backend auto
```

### 2. Integrate with `cargo` (Any Rust Version)

```powershell
$env:RUSTC_WRAPPER = "C:\path\to\gpurustc.exe"
$env:GPURUSTC_MIR_OFFLOAD = "1"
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
