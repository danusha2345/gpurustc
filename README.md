# gpurustc

**GPU-accelerated Rust compiler & CUDA x86-64 codegen backend.**

`gpurustc` offloads parallelizable Rust compilation phases — lexical analysis, token statistics, MIR optimization, register allocation, and native x86-64 machine-code generation — onto NVIDIA CUDA cores.

- **Any NVIDIA GPU:** precompiled universal fatbin (`sm_75` Turing, `sm_80`/`sm_86` Ampere, `sm_89` Ada, `sm_90` Hopper, `sm_100`/`sm_120` Blackwell + embedded `compute_75` PTX fallback), zero-dependency dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`).
- **Any Rust version:** integrates with `stable`, `beta`, and `nightly` (`rustc 1.75`..`1.100+`) via `RUSTC_WRAPPER=gpurustc` with zero `rustc_driver` internal ABI coupling (see [docs/RUSTC_INTEGRATION.md](docs/RUSTC_INTEGRATION.md)).
- **Bit-exact verification:** `--backend verify` checks every GPU lex state and every generated x86-64 instruction byte-for-byte against the CPU reference oracle.

---

## Verified Benchmarks (RTX 3090, `v0.6.0`)

Measured live on NVIDIA GeForce RTX 3090 vs `rustc 1.100.1` (AMD EPYC 64-core host):

| Workload | Size | `gpurustc` (RTX 3090) | Baseline / Notes |
| --- | --- | --- | --- |
| **Scale compile (20K funcs)** | 180K LOC (3.25 MB) | **16.23 ms** (`11.09M LOC/s`) | **225×** faster than `rustc -O3` (`3,661 ms`), **562×** faster than `rustc -O0` (`9,126 ms`); GPU lex+spans `2.33 ms`, codegen `3.90 ms` (`3.84 GB/s`) |
| **Scale compile (100K funcs)** | 900K LOC (16.29 MB) | **66.50 ms** (`13.53M LOC/s`) | `78.4 MB` x86-64 emitted (`lex+spans 8.67 ms`, `parse 41.51 ms`, `codegen 16.32 ms` @ `4.58 GB/s`, 0 CUDA spills) |
| **Real corpus (`ripgrep` + `tokio`)** | 931 files, 256,624 LOC (8.15 MB) | **3.06 ms** (`83.91M LOC/s`, `2,665 MB/s`) | 3-pass Blelloch DFA + VRAM token/keyword stats (zero `states` D2H) |
| **Real corpus (`ripgrep` verify)** | 107 files, 58,541 LOC (1.95 MB) | **1.31 ms** (`44.53M LOC/s`, `1,486 MB/s`) | `--backend verify`: 100% byte-for-byte + stats parity with CPU |
| **Real `rustc --emit=mir` (`f64` SSE2)** | `rustc 1.100.1` MIR | **0.91 ms** GPU codegen | `--backend verify` bit-exact IEEE-754 `f64` (`addsd`/`subsd`/`mulsd`/`divsd`/`ucomisd` NaN-safe) |
| **Real `rustc --emit=mir` (`sha256_mix`)** | `rustc 1.100.1` MIR | **10.16 ms** GPU codegen | `--backend verify` bit-exact; generated code runs **1.45× faster than `rustc -O0`** (`4.95 ms` vs `7.17 ms`) |
| **Real `rustc --emit=mir` (`dct_sad_4x4`)** | `rustc 1.100.1` MIR | **9.57 ms** GPU codegen | `--backend verify` bit-exact; generated code runs **2.77× faster than `rustc -O0`** (`1.32 ms` vs `3.65 ms`) |

Also verified on real MIR extracted from `tokio/src/util/bit.rs` (`mask_for`, `unpack`) and `ripgrep` (`grep-printer::is_space`).

---

## Architecture

```text
Rust Source (.rs) ──► [Phase 1: 3-Pass Shared-Memory Blelloch DFA Monoid Lexer (CUDA)]
                           │  O(log N) parallel scan + VRAM token/keyword stats
                           ▼
                      [Phase 2: Parallel Frontend / rustc --emit=mir Importer]
                           │  Flat #[repr(C)] MirModule (zero heap pointers)
                           │  + MIR optimizer (const-fold, strength-red, copy-prop, DCE)
                           ▼
                      [Phase 3: Massively Parallel x86-64 Codegen (1 CUDA thread / fn)]
                           │  Loop-weighted regalloc (11 Win64 / 9 SysV regs),
                           │  k_mir_to_x86_64_small (624 B lmem, 0 spills)
                           ▼
                      Native x86-64 Machine Code ──► COFF (.obj) / ELF64 (.o) / Win64 JIT
```

### Workspace Crates

| Crate | Purpose |
| --- | --- |
| `gpurustc-ir` | `#[repr(C)]` flat VRAM-ready IR (`Token`, `MirModule`, `MirFuncHeader`, `MirInst`, `CodegenResult`). |
| `gpurustc-lexer` | 9-state DFA monoid parallel Rust lexer, `dfa_token_stats`, and CPU reference oracle. |
| `gpurustc-frontend` | Multi-threaded two-pass Rust subset parser (calls, recursion, loops, pointers) lowering to flat MIR. |
| `gpurustc-codegen` | Loop-weighted x86-64 register allocator, MIR optimizer, Win64/SysV emitter, COFF/ELF64 writer, Win64 JIT. |
| `gpurustc-cuda` | Zero-dependency dynamic CUDA Driver API loader (`nvcuda.dll` / `libcuda.so.1`) & fatbin/PTX launcher. |
| `gpurustc-cli` | CLI (`run`, `compile`, `mir-compile`, `corpus`, `bench`) + universal `RUSTC_WRAPPER` mode. |

---

## Quick Start

### 1. Use Prebuilt Release (Windows x64)

Download the latest release zip from Releases (contains `gpurustc.exe` and `gpurustc_kernels.fatbin`):

```powershell
# Self-diagnostic (GPU, CUDA fatbin, rustc, live fib(20) parity check)
.\gpurustc.exe doctor

# Compile & JIT-execute a Rust file on GPU (verified byte-for-byte vs CPU)
.\gpurustc.exe run examples\fib.rs --fn fib --arg 20 --backend verify

# Compile real rustc --emit=mir on GPU to native x86-64
rustc --crate-type lib --emit=mir -O benchmarks\sha256_mix.rs -o sha256_mix.mir
.\gpurustc.exe mir-compile sha256_mix.mir --fn bench_hash --arg 16 --arg 42 --backend verify

# Lex & analyze a real Rust codebase on GPU
.\gpurustc.exe corpus path\to\rust-repo --backend gpu

# Scale benchmark (20,000 functions / 180K LOC)
.\gpurustc.exe bench --funcs 20000 --backend auto
```

### 2. Integrate with `cargo` (Any Rust Version)

```powershell
$env:RUSTC_WRAPPER = "C:\path\to\gpurustc.exe"
$env:GPURUSTC_MIR_OFFLOAD = "1"
cargo build
```

Set `GPURUSTC_WRAPPER_VERBOSE=1` to inspect per-crate offload diagnostics. Details: [docs/RUSTC_INTEGRATION.md](docs/RUSTC_INTEGRATION.md).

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
