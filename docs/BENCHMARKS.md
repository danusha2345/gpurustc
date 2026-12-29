# gpurustc Benchmarks & Wave History

All measurements below were collected on the same reference machine so wave-by-wave progress is directly comparable:

- **GPU:** NVIDIA GeForce RTX 3090 (24 GB VRAM, Ampere `sm_86`)
- **Host CPU:** AMD EPYC 64-core (Windows x64 & Linux x64)
- **Baseline `rustc`:** `rustc 1.100.1` (Windows x64) and `rustc 1.85.1` (Linux x64)
- **Kernel module:** Universal `cuda/gpurustc_kernels.fatbin` (`sm_75`..`sm_120` SASS + `compute_75` PTX fallback)

---

## 1. Wave-by-Wave Scale Compilation Progression (RTX 3090)

End-to-end compile throughput (`gpurustc bench`, 9 LOC/function synthetic crate, full lex → parse → optimize → x86-64 codegen):

| Wave / Release | Peak Throughput | Scale Workload | Key Architectural Milestone |
| --- | ---: | --- | --- |
| `v0.1.0` | — | Initial bring-up | 9-state DFA monoid lexer + CUDA x86-64 codegen + COFF `.obj` / Win64 JIT |
| `v0.2.0` | **4.49M LOC/s** | 20K–100K funcs | 3-pass shared-memory GPU Blelloch DFA scan, `Call`/`Load64`/`Store64`, ELF64 `.o` |
| `v0.3.0` | **6.92M LOC/s** | 20K–100K funcs | Multi-threaded parallel parser (3.2× faster) + loop-weighted x86-64 regalloc (4.3× faster code) |
| `v0.4.0` | **8.51M LOC/s** | 20K–100K funcs | Universal `sm_75..sm_120` fatbin (0 ms PTX JIT), GPU token-stats kernel, MIR optimizer |
| `v0.5.0` | **8.04M LOC/s** | 20K funcs (`22.38 ms`) / 100K funcs (`113.13 ms`, `7.96M LOC/s`) | `k_mir_to_x86_64_small` (−84% local mem, 0 CUDA spills, `4.65 GB/s` codegen), universal `RUSTC_WRAPPER` |
| `v0.6.0` | **13.53M LOC/s** | 100K funcs (`66.50 ms`) / 20K funcs (`16.23 ms`, `11.09M LOC/s`) | GPU 3-pass brace-depth fn-span index + parallel slice parser, SSE2 `f64`, `gpurustc doctor` |
| `v0.7.0` | **31.38M LOC/s** | 100K funcs (`28.68 ms`) / 20K funcs (`6.41 ms`, `28.07M LOC/s`) | 100% VRAM-resident E2E GPU parser (`k_parse_fns_gpu`), zero MIR host roundtrip, MIR SROA/slices |
| `v0.8.0` | **36.11M LOC/s** | 100K funcs (`24.92 ms`) / 20K funcs (`5.33 ms`, `33.75M LOC/s`) | VRAM GPU MIR optimizer (`k_optimize_mir_gpu`, −30% code size → `81.6 MB` @ `7.33 GB/s`), `Option`/`Result`/enum MIR |
| `v0.9.0` | **36.11M LOC/s** (`161M LOC/s` lex+spans) | 100K funcs (`24.92–26.98 ms`) / 20K funcs (`5.33–5.85 ms`, `30.76–33.75M LOC/s`) | Zero-sort GPU prefix fn-span discovery (`k_find_fn_spans_ordered`, `5.59 ms` / **161M LOC/s**, −25.4% lex+spans), Windows x64 + Linux x64 parity, `Poll<T>`/`NonZero<T>`/`Range<T>` MIR (`tokio --features full`: **35 funcs** across 4 crates) |

### `v0.9.0` Breakdown vs `rustc 1.100.1` (Windows x64) & `rustc 1.85.1` (Linux x64)

| Workload | Size | `gpurustc` (RTX 3090) | Stage Breakdown | Baseline / Speedup |
| --- | --- | ---: | --- | --- |
| **20K funcs (100% VRAM E2E)** | 180K LOC (`3.25 MB`) | **5.33–5.85 ms** (`30.76–33.75M LOC/s`) | zero-sort GPU `lex+spans 1.43 ms` · GPU parse `1.42 ms` · GPU opt+codegen `2.16 ms` (`7.20 GB/s`) | **625×–687×** vs `rustc -O3` (`3,661 ms`), **1,560×–1,712×** vs `rustc -O0` (`9,126 ms`) |
| **100K funcs (100% VRAM E2E)** | 900K LOC (`16.29 MB`) | **24.92–26.98 ms** (`33.36–36.11M LOC/s`) | zero-sort GPU `lex+ordered-spans 5.59 ms` (**161M LOC/s**, −25.4%) · GPU parse `6.81 ms` · GPU opt+codegen `10.62 ms` (`7.33 GB/s`) | `81.6 MB` optimized x86-64 (−30% size vs `v0.7.0` `116.8 MB`, 0 CUDA spills) |

---

## 2. Real-World Rust Corpus Lexing & Analysis

| Corpus | Size | `gpurustc` (RTX 3090) | Throughput | Mode / Notes |
| --- | --- | ---: | ---: | --- |
| **`ripgrep` + `tokio`** | 931 files, 256,624 LOC (`8.15 MB`) | **3.06 ms** | **83.91M LOC/s** (`2,665 MB/s`) | `--backend gpu` (3-pass Blelloch DFA + VRAM token/keyword stats, zero `states` D2H) |
| **`ripgrep` (verified)** | 107 files, 58,541 LOC (`1.95 MB`) | **1.31 ms** | **44.53M LOC/s** (`1,486 MB/s`) | `--backend verify` (100% byte-for-byte + stats parity with CPU oracle) |

---

## 3. Real `rustc --emit=mir` GPU Codegen & Execution Benchmarks

All kernels below are compiled from real `rustc 1.100.1 --emit=mir` output and verified byte-for-byte against the CPU reference oracle (`--backend verify`):

| Benchmark / Crate | GPU Codegen Time | Runtime / Offload Result | Notes |
| --- | ---: | --- | --- |
| **`sha256_mix`** (`benchmarks/sha256_mix.rs`) | **10.16 ms** | **1.45× faster than `rustc -O0`** (`4.95 ms` vs `7.17 ms`) | Loop-weighted regalloc (11 Win64 / 9 SysV regs), bit-exact `bench_hash(16, 42)` |
| **`dct_sad_4x4`** (`benchmarks/dct_sad_4x4.rs`) | **9.57 ms** | **2.77× faster than `rustc -O0`** (`1.32 ms` vs `3.65 ms`) | Bit-exact `bench_video_kernel(64, 1337)` |
| **SROA struct (`struct Acc`)** | **0.62 ms** | Bit-exact `sroa_state_machine(16) == 389` | Scalar replacement of aggregates + loop state machine |
| **IEEE-754 `f64` (SSE2)** | **0.91 ms** | Bit-exact `addsd`/`subsd`/`mulsd`/`divsd`/`ucomisd` | NaN-safe ordered/unordered comparisons |
| **`Option` / `checked_*` MIR** | Bit-exact GPU verify | `option_checked_mix(10, 5) == 25` | Live `ripgrep` `cargo check` offloads **37 functions** (`4,106 B .text`, +37% funcs / +57% `.text`) across 7 crates (`regex_syntax`, `memchr`, `core_detect`, `shlex`, `anyhow`, `scopeguard`, `zmij`) |
| **`tokio` `Poll` + `Range` MIR** | **0.66 ms** | Bit-exact `tokio_poll_range_mix(5, 10) == 15` | Live `cargo build -p tokio --features full` offloads **35 functions** across **4 crates** (`tokio`, `bytes`, `socket2`, `mio`) on Windows x64 & Linux x64 |

---

## 4. Reproducing Benchmarks Locally

### Prerequisites

Build `gpurustc` in release mode and verify your environment:

```bash
cargo build --release --workspace
./target/release/gpurustc doctor
```

(On Windows PowerShell, use `.\target\release\gpurustc.exe`.)

### Scale Compile Benchmark (20K / 100K Functions)

```bash
# 20,000 functions (180K LOC)
./target/release/gpurustc bench --funcs 20000 --backend auto

# 100,000 functions (900K LOC)
./target/release/gpurustc bench --funcs 100000 --backend auto

# CPU-only baseline for comparison
./target/release/gpurustc bench --funcs 20000 --backend cpu
```

### Head-to-Head vs `rustc -O0` / `rustc -O3` (Cross-Platform One-Liner)

Run an automatic head-to-head comparison against your locally installed `rustc -O0` and `rustc -O3` on Windows or Linux (prints compile ms, kLOC/s, and speedup `Nx`, and cleans up all temporary `.rs`/`.rlib` files automatically):

```bash
./target/release/gpurustc bench --funcs 20000 --compare-rustc
```

(On Windows PowerShell, use `.\target\release\gpurustc.exe bench --funcs 20000 --compare-rustc`, or run the full multi-scale + JIT execution script: `.\benchmarks\bench_vs_rustc.ps1 -Funcs 2000,20000 -ExecIters 1000`.)

### Real Corpus Lexing (`ripgrep`, `tokio`, or any Rust repo)

```bash
# Fast VRAM-only GPU corpus scan
./target/release/gpurustc corpus /path/to/rust-repo --backend gpu

# Byte-for-byte verified GPU vs CPU parity scan
./target/release/gpurustc corpus /path/to/rust-repo --backend verify
```

### Real `rustc --emit=mir` Kernel Benchmarks

```bash
# SHA-256 mix kernel
rustc --crate-type lib --emit=mir -O benchmarks/sha256_mix.rs -o sha256_mix.mir
./target/release/gpurustc mir-compile sha256_mix.mir --fn bench_hash --arg 16 --arg 42 --backend verify

# 4x4 DCT / SAD video kernel
rustc --crate-type lib --emit=mir -O benchmarks/dct_sad_4x4.rs -o dct_sad_4x4.mir
./target/release/gpurustc mir-compile dct_sad_4x4.mir --fn bench_video_kernel --arg 64 --arg 1337 --backend verify
```

### Live `cargo` Offload Stats (`RUSTC_WRAPPER`)

```bash
export RUSTC_WRAPPER="$(pwd)/target/release/gpurustc"
export GPURUSTC_MIR_OFFLOAD=1
cargo check
./target/release/gpurustc cargo-stats
```
