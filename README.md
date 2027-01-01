# gpurustc

**GPU-accelerated Rust compiler & dual NVIDIA CUDA + AMD HIP/ROCm x86-64 codegen backend.**

![gpurustc Wave 5A & 5B — Cross-GPU & Adaptive RAM Benchmarks](docs/benchmarks_amd_hip.png)

## Why `gpurustc`? What It Gives You

Rust compilation is notoriously CPU-bound: LLVM spends most of its time sequentially lowering, optimizing, and emitting machine code function-by-function across a handful of CPU cores. Meanwhile, modern **NVIDIA and AMD GPUs** sit idle during builds with **thousands of compute cores** and **hundreds of GB/s of VRAM bandwidth**.

`gpurustc` puts your GPU to work on the massively parallel parts of Rust compilation from a **single codebase and a single `.cu` kernel file**:

- **Up to `111.68M LOC/s` (`2,033.2 MB/s`) full E2E codegen throughput (`1M` funcs / `9.0M LOC` in `80.59 ms`, `500K` in `46.30 ms`):** Wave 5A adds an adaptive host RAM budget controller (`ram_budget.rs`), `+12.5%` VRAM scratch headroom, and `12 MiB` CUDA auto-chunking (`> 24 MiB`), compiling, optimizing, and compacting **9.00M LOC (1,000,000 functions → 112.00 MB of native x86-64 machine code) in `80.59 ms` median** on `2× RTX 3090` (**`1.25×` faster** than `v1.2.0`'s `100.72 ms`), **`46.30 ms` on `500K` `2× GPU` (`1.15×`)**, and **`53.76 ms` on `500K` `1× GPU` (`1.47×`!)** (`90.11 ms` on `1× RTX 5090`, `93.36 ms` on `1× RX 9070 XT`, `95.54 ms` on `1× RX 7800 XT`; `20K` funcs in `4.33–4.95 ms` on NVIDIA / `16.18–19.83 ms` on AMD — **`114×`–`950×` faster than `rustc -O3`** and **`269×`–`2,003×` faster than `rustc -O0`**).
- **Multi-GPU & instant real-codebase lexing (up to `317.42M LOC/s` on `ruff`, `170.64M LOC/s` on `Mega 9×`):** generic zero-project-tuning 32-bit coalesced 64-bit DFA monoid scanner with fused `k_dfa_apply_and_token_stats` (zero global `states` VRAM buffer) + **Wave 5A parallel 16-thread direct-buffer corpus loader** (cuts `ruff` CLI wall-clock by **`-19.3%..-20.5%`**, `io_read` `16.5–17.4 ms`), scanning **9 real Rust mega-repositories (3.34M–3.36M LOC, ~109 MB)** in **`19.57 ms`** (`2× RTX 3090`, **`55.0×` vs Ryzen 9 7950X**), **`23.27 ms`** (`1× RTX 5090`, **`144.22 MLOC/s`**, **`65.71×`**), and **`54.81 ms`–`79.27 ms`** on single AMD RDNA 3/4 GPUs (WSL2).
- **Runs on official NVIDIA & AMD drivers (zero runtime SDK needed):**
  - **NVIDIA CUDA:** ships a single universal fatbin (`sm_75` Turing through `sm_120` Blackwell + `compute_75` PTX fallback) loaded dynamically via `nvcuda.dll` / `libcuda.so.1`.
  - **AMD HIP / ROCm:** compiles the exact same [`cuda/gpurustc_kernels.cu`](cuda/gpurustc_kernels.cu) to `.hsaco` (`./scripts/build_hip_kernels.sh --native|--all`) and dynamically loads `libamdhip64.so` (ROCm 5/6/7) or `amdhip64_6.dll` / `amdhip64.dll` using ABI-stable driver symbols — verified live on **RDNA 3 (`RX 7800 XT`, `RX 7900 XTX`)** and **RDNA 4 (`RX 9070 XT`)**. Details: [docs/AMD_HIP.md](docs/AMD_HIP.md).
- **Faster debug-tier execution than `rustc -O0`:** GPU-side loop-weighted register allocation (11 Win64 / 9 SysV physical registers) + MIR optimizer produces native x86-64 that runs **1.45×–2.77× faster than `rustc -O0`** on crypto (`sha256_mix`) and video (`dct_sad_4x4`) kernels — while compiling in milliseconds.
- **Works with ANY installed Rust version:** plugs into `cargo` via `RUSTC_WRAPPER=gpurustc` (`stable`, `beta`, `nightly`, `1.85`..`1.101+`) without fragile `rustc_driver` internal ABI coupling, with automatic crate-hash GPU routing across multiple cards and seamless fallback to `rustc` for unsupported functions.
- **Warm GPU daemon + adaptive RAM LRU cache (`Wave 5B`):** `gpurustc daemon start --background` keeps CUDA/HIP contexts, `.fatbin`/`.hsaco` modules, and an adaptive `hash(MIR + ABI) → x86-64` LRU cache (`min(10% free RAM, 2 GiB)`) resident in memory (non-inheriting detached Windows `CreateProcessW`). Across **12 real `rustc` crates (1,200 functions)**, eliminates per-crate cold driver init (**`3,406 ms → 2,408 ms`, `1.41×` faster wall-clock**), cuts cache-hit codegen **`7.85 → 0.97 ms` (`8.1×`)**, compacts `.gpurustc.obj` **`5.9×`** (`1,040 KB → 176 KB`), and matches **1,200/1,200 machine-code symbols byte-for-byte** (`12×4` SHA-256 identical).

> **Current status (`main` — Wave 5B, post-`v1.2.0`):** Cross-platform (Windows x64 + Linux x64) **Multi-GPU** 100% VRAM-resident GPU compiler & `rustc --emit=mir` codegen backend supporting both **NVIDIA CUDA** and **AMD HIP/ROCm**, with a **warm persistent GPU daemon (`gpurustc daemon start|status|stop`) + adaptive RAM LRU codegen cache** (`hash(MIR + ABI) → x86-64`, `min(10% free RAM, 2 GiB)`). Built to be **100% universal** — zero project-specific hacks. Full VRAM pipeline (`k_dfa_block_scan` → `k_dfa_apply_and_brace_scan` → `k_find_fn_spans_ordered` → `k_parse_fns_gpu` → `k_optimize_mir_gpu` → `k_mir_to_x86_64_small` → `k_compact_code_*`), adaptive host RAM budget (`ram_budget.rs`, `GPURUSTC_RAM_BUDGET_MB`, surfaced in `gpurustc doctor`), `12 MiB` CUDA auto-chunking (`> 24 MiB`, exact alloc `≤ 24 MiB` — zero `100K` regression!), parallel 16-thread direct-buffer corpus loader, async streams + opt-in 2-stream double-buffering (`GPURUSTC_PIPELINE=1`) & `HostRegister` (`GPURUSTC_HOST_REGISTER=1`), batched D2H overlapped with parallel CPU name extraction, AMDGPU zero-scratch LDS MIR optimizer (`141 → 32 VGPR, 0 B scratch`), `GpuCompilerPool` (`--gpus auto|all|0,1`, `--backend auto|gpu|cuda|hip|cpu|verify`), `--verify-exec` runtime parity on Windows & Linux x64, `i64`/`u64`/`i32`/`u32`/`u16`/`u8`/`bool`, IEEE-754 `f64`/`f32`, SROA structs/tuples/`Option<T>`/`Result<T, E>`/`Poll<T>`/`NonZero<T>`/`Range<T>`/enums, zero-sized closure combinator inlining, `&[u8]`/`&[u32]`/`&[i64]`/`&str` slices, real `rustc` COFF (`.obj`) & ELF64 (`.o`) linking, `gpurustc doctor`, `gpurustc cargo-stats`, and `gpurustc bench --compare-rustc`. Tested end-to-end across **5 distinct GPUs** and **9 real GitHub repositories** (`cargo exit=0`, **`78/78` Windows tests**, `64/64` Linux tests). Detailed reports: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/AMD_HIP.md](docs/AMD_HIP.md).

---

## Live Multi-GPU Benchmarks — Wave 4 (AMD RDNA 3/4 + NVIDIA Ampere & Blackwell)

Verified live across **5 GPUs & 4 architectures** (`100%` exact token parity `GPU == CPU` across all 9 real Rust repos + `Mega 9×`, `8/8 PASS` live JIT execution parity, and `RUSTC_WRAPPER cargo check ripgrep` offloading **72 real functions across 7 crates** on every GPU):

| GPU (Arch / Environment) | Host CPU | `20K` Cold (vs `rustc -O3`) | `100K` (ms / MLOC/s) | `500K` (ms / MLOC/s / vs CPU) | `Mega 9×` (3.36M LOC, 108.7 MB) |
| --- | --- | ---: | ---: | ---: | ---: |
| **AMD RX 7800 XT** (`gfx1101`, RDNA 3, WSL2) | Ryzen 7 7700X (16T) | **16.18 ms** (`148.6×`) | **38.35 ms** (`23.47M`) | **95.54 ms** (`47.10M` / **`32.2×`**) | **76.76 ms** (`43.72M`, **`11.78×`**) |
| **AMD RX 9070 XT** (`gfx1201`, RDNA 4, WSL2) | Ryzen 7 7700 (16T) | **19.83 ms** (`113.6×`) | **37.49 ms** warm (`24.01M`) | **93.36 ms** (`48.20M` / **`33.5×`**) | **79.27 ms** (`42.34M`, **`10.80×`**) |
| **AMD RX 7900 XTX** (`gfx1100`, RDNA 3, WSL2) | i5-14600K / 3900X | **26.98 ms** (`144.4×`, W4) | **50.36 ms** (W3) / `56.13 ms` | **116.59 ms** (`38.60M`, W3) / `128.72 ms` (`46.2×`, W4) | **54.81 ms** (`61.23M`, **`15.97×`**, W3) |
| **NVIDIA RTX 5090** (`sm_120`, Blackwell, WSL2) | Core i7-6700K (8T) | **4.95 ms** (**`949.8×`**) | **21.42 ms** warm (`42.02M`) | **90.11 ms** warm (`49.94M` / **`66.3×`**) | **23.27 ms** (**`144.22M`**, **`65.71×`**) |
| **2× NVIDIA RTX 3090** (`sm_86`, bare-metal Win) | Ryzen 9 7950X / EPYC | **4.33 ms** (**`854.8×`**) | **12.77–12.98 ms** (**`70.50M`**) | **45.55 ms** (**`98.79M`**) | **19.57 ms** (**`170.64M`**, **`55.0×`**) |

> On `2× RTX 3090` (Wave 5A 3-round medians, pure defaults, `8/8 PASS`), **`1M` funcs (`9.0M LOC` → `112 MB` x86-64) completes in `80.59 ms` (`111.68M LOC/s`, `2,033.2 MB/s`, `1.25×` vs `v1.2.0`)**, `500K` drops to **`46.30 ms` (`2× GPU`, `1.15×`) / `53.76 ms` (`1× GPU`, `1.47×`!)**, and `ruff` corpus runs at **`317.42M LOC/s`** (`2.78 ms` GPU, CLI wall `-19.3%..-20.5%`). On SaladCloud WSL2 (`/dev/dxg`), AMD RDNA 3/4 cards (`RX 7800 XT` & `RX 9070 XT`) beat 16-thread Ryzen 7 CPUs on **9 of 10** real repositories (`ruff` **`10.7×`**, `bevy` **`10.7×`**, `rust-analyzer` **`8.9×`**, `nushell` **`8.9×`**, `ripgrep` **`1.54×`**, `serde` **`1.38×`**), while `RTX 5090` beats CPU on **10 of 10** (`rust-analyzer` **`3.94 ms` / `152.09 MLOC/s`**, `hashbrown` **`0.68 ms` / `19.50×`**). Full per-repo & Wave 5A A/B tables: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/AMD_HIP.md](docs/AMD_HIP.md).

---

## Bare-Metal Multi-GPU Benchmarks (`1×` / `2×` RTX 3090 vs AMD Ryzen 9 7950X)

![gpurustc — Bare-Metal CPU vs 1× GPU vs 2× GPU Benchmarks](docs/benchmarks_v1_1.png)

Measured live (`v1.1.0` cold-cache baseline; Wave 5A on `2× RTX 3090` further accelerated `500K` from `81.30 ms` → **`46.30 ms`** median and `1M` funcs to **`80.59 ms` / `111.68M LOC/s`**) in separate fresh processes (`110` files cleared from `NVIDIA\ComputeCache`, `CUDA_CACHE_DISABLE=1`, `CARGO_INCREMENTAL=0`, **GPU executed before CPU**) on **`1×` and `2×` NVIDIA GeForce RTX 3090** vs **`AMD Ryzen 9 7950X (16C/32T)`** (`rustc 1.100.1`, `nushell` pinned to `rustc 1.99.1`) and Linux x64 (`rustc 1.85.1`):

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
| **5-project `cargo check` (`exit=0`)** | 1,405 files, 486,691 LOC | `4.78 ms` (`1×`, `101.89M LOC/s`) | Offloaded: **`ripgrep` 41 funcs** (`72` on `rustc 1.101` Linux/HIP), **`tokio --features full` 35 funcs**, **`regex` 26 funcs**, **`hashbrown` 12 funcs**, `serde` 0 (pure generics) |
| **Closure + `f32` + `NonZero`** | `rustc 1.100.1` MIR | **bit-exact GPU verify** | `v10_closure_nonzero_f32(10) = 8` (`NonZeroU64::new.map(\|n\| n.get()*3).unwrap_or(7)` + `f32` + `div_ceil`) |
| **`tokio` `Poll` + `Range`** | `rustc 1.100.1` MIR | **0.66 ms** GPU codegen | `--backend verify` bit-exact `tokio_poll_range_mix(5, 10) = 15`; live `tokio --features full` offloads **35 funcs / 4 crates** |
| **`Option` / `checked_*`** | `rustc 1.100.1` MIR | **bit-exact GPU verify** | `option_checked_mix(10, 5) = 25`; live `ripgrep` offloads **41 funcs** |
| **SROA struct & `f64` SSE2** | `rustc 1.100.1` MIR | **0.62 ms** / **0.91 ms** | `--backend verify` bit-exact `struct Acc` (`389`) and IEEE-754 `f64` (`addsd`/`subsd`/`mulsd`/`divsd`/`ucomisd`) |
| **`sha256_mix` / `dct_sad_4x4`** | `rustc 1.100.1` MIR | **10.16 ms** / **9.57 ms** | Generated x86-64 runs **1.45×** (`sha256_mix`) and **2.77×** (`dct_sad_4x4`) faster than `rustc -O0` |

Also verified on real MIR extracted from `tokio/src/util/bit.rs` (`mask_for`, `unpack`) and `ripgrep` (`grep-printer::is_space`).

---

## Architecture

```text
Rust Source (.rs) ──► [Phase 1: 3-Pass 64-bit DFA Monoid Lexer (CUDA / AMD HIP)]
                           │  32-bit coalesced scan + fused brace/token kernels
                           ▼
                      [Phase 2: GPU VRAM Parser / rustc --emit=mir Importer]
                           │  Flat #[repr(C)] MirModule (zero heap pointers)
                           │  + GPU MIR optimizer (const-fold, copy-prop, DCE, AMDGPU LDS)
                           ▼
                      [Phase 3: Massively Parallel x86-64 Codegen (1 GPU thread / fn)]
                           │  Loop-weighted regalloc (11 Win64 / 9 SysV regs),
                           │  VRAM code compaction, async D2H + parallel CPU name overlap
                           ▼
                      Native x86-64 Machine Code ──► COFF (.obj) / ELF64 (.o) / Win64 & Linux SysV JIT
```

### Workspace Crates

| Crate | Purpose |
| --- | --- |
| `gpurustc-ir` | `#[repr(C)]` flat VRAM-ready IR (`Token`, `MirModule`, `MirFuncHeader`, `MirInst`, `CodegenResult`). |
| `gpurustc-lexer` | 9-state DFA monoid parallel Rust lexer, `dfa_token_stats`, and CPU reference oracle. |
| `gpurustc-frontend` | Multi-threaded two-pass Rust subset parser & GPU fn-span slice parser lowering to flat MIR. |
| `gpurustc-codegen` | Loop-weighted x86-64 register allocator, MIR optimizer, Win64/SysV emitter (int + SSE2 `f64`/`f32`), COFF/ELF64 writer, Win64 & Linux SysV W^X JIT. |
| `gpurustc-cuda` | Zero-dependency dynamic NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`) & AMD HIP/ROCm (`amdhip64*.dll` / `libamdhip64.so`) loader, async streams, scratch cache & multi-GPU pool. |
| `gpurustc-cli` | CLI (`doctor`, `run`, `compile`, `mir-compile`, `corpus`, `bench`, `cargo-stats`) + universal `RUSTC_WRAPPER` mode. |

---

## Quick Start

### 1. Use Prebuilt Release (Windows x64 & Linux x64)

Download `gpurustc-v1.2.0-win64.zip` (Windows) or `gpurustc-v1.2.0-linux-x64.tar.gz` (Linux) from Releases — both include the `gpurustc` binary, universal NVIDIA `sm_75`..`sm_120` `gpurustc_kernels.fatbin`, and shared `cuda/gpurustc_kernels.cu` + AMD ROCm/HIP build scripts:

```powershell
# Self-diagnostic across ALL detected GPUs (CUDA fatbin, rustc, live fib(20) parity check)
.\gpurustc.exe doctor

# Head-to-head benchmark vs your installed rustc -O0 and rustc -O3
.\gpurustc.exe bench --funcs 20000 --compare-rustc

# Multi-GPU scale benchmark (100,000–500,000 functions, verified runtime execution)
.\gpurustc.exe bench --funcs 100000 --gpus all --verify-exec

# Explicitly select AMD HIP or NVIDIA CUDA backend (default: auto)
./gpurustc bench --funcs 100000 --backend hip --verify-exec

# Compile & JIT-execute a Rust file on GPU (verified byte-for-byte vs CPU)
.\gpurustc.exe run examples\fib.rs --fn fib --arg 20 --backend verify

# Compile real rustc --emit=mir on GPU to native x86-64
rustc --crate-type lib --emit=mir -O benchmarks\sha256_mix.rs -o sha256_mix.mir
.\gpurustc.exe mir-compile sha256_mix.mir --fn bench_hash --arg 16 --arg 42 --backend verify

# Lex & analyze a real Rust codebase across multiple GPUs
.\gpurustc.exe corpus path\to\rust-repo --backend gpu --gpus all
```

### 2. Integrate with `cargo` (Any Rust Version, NVIDIA or AMD)

```powershell
# Windows (PowerShell) — start warm GPU daemon once (auto-exits when idle)
.\gpurustc.exe daemon start --background --gpus all
$env:RUSTC_WRAPPER = "C:\path\to\gpurustc.exe"
$env:GPURUSTC_MIR_OFFLOAD = "1"
$env:GPURUSTC_DAEMON = "auto"        # auto | 1 | 0
$env:GPURUSTC_GPU_BACKEND = "auto"   # auto | cuda | hip
$env:GPURUSTC_GPUS = "auto"          # auto | all | 0,1
cargo build
# Inspect cache hit rate or stop daemon:
.\gpurustc.exe daemon status
.\gpurustc.exe daemon stop
```

```bash
# Linux (NVIDIA CUDA or AMD ROCm/HIP)
export RUSTC_WRAPPER="/path/to/gpurustc"
export GPURUSTC_MIR_OFFLOAD=1
export GPURUSTC_GPU_BACKEND=auto     # auto | cuda | hip
cargo build
```

Set `GPURUSTC_WRAPPER_VERBOSE=1` to inspect per-crate offload diagnostics (writes `<crate>.gpurustc.obj` and `<crate>.gpurustc.json`). Details: [docs/RUSTC_INTEGRATION.md](docs/RUSTC_INTEGRATION.md).

### 3. Build from Source (NVIDIA CUDA & AMD HIP/ROCm)

Requires Rust toolchain (`cargo` / `rustc`) and optionally CUDA Toolkit (`nvcc`) or AMD ROCm/HIP (`hipcc`):

```powershell
# Windows — optional: rebuild universal NVIDIA sm_75..sm_120 + compute_75 PTX fatbin
.\cuda\build_kernels.ps1

# Windows — optional: build AMD HIP .hsaco (requires AMD HIP SDK)
.\cuda\build_hip_kernels.ps1

# Test & build release binary
cargo test --workspace
cargo build --release --workspace
```

```bash
# Linux AMD ROCm (RX 6800/7800/7900/9070, Instinct MI100/MI210/MI300X)
./scripts/build_hip_kernels.sh --native   # or --all for multi-arch .hsaco bundle
cargo test --workspace && cargo build --release --workspace
./target/release/gpurustc doctor
./target/release/gpurustc bench --funcs 100000 --backend hip --verify-exec
```

Full AMD ROCm setup, env vars (`GPURUSTC_CHUNK_MB`, `GPURUSTC_PINNED_HOST`, `GPURUSTC_PROFILE`), and turnkey test scripts (`scripts/vast_amd_test.sh`, `scripts/vast_cuda_test.sh`): [docs/AMD_HIP.md](docs/AMD_HIP.md).

---

## Mirrors

- **GitHub:** https://github.com/danusha2345/gpurustc
- **GitLab:** https://gitlab.com/pipecpriam/gpurustc
- **Forgejo:** https://git.danik2files.ru/danik/gpurustc
