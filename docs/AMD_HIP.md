# AMD HIP / ROCm Backend (`feat/amd-hip`)

![AMD HIP RX 7900 XTX Wave 3 Benchmarks](benchmarks_amd_hip.png)

`gpurustc` supports **both NVIDIA CUDA and AMD HIP/ROCm** from the exact same codebase and the exact same GPU kernel source ([`cuda/gpurustc_kernels.cu`](../cuda/gpurustc_kernels.cu)):

- **Zero compile-time SDK dependencies:** dynamically loads `libamdhip64.so` on Linux (honoring `ROCM_PATH` / `HIP_PATH`) and `amdhip64_6.dll` / `amdhip64.dll` on Windows.
- **ABI-stable across ROCm 5/6/7:** uses only stable driver-level symbols (`hipInit`, `hipGetDeviceCount`, `hipDeviceGet`, `hipDeviceGetName`, `hipSetDevice`, `hipModuleLoadData`, `hipModuleUnload`, `hipModuleGetFunction`, `hipMalloc`, `hipFree`, `hipMemcpy`, `hipModuleLaunchKernel`, `hipDeviceSynchronize`, optional `hipHostMalloc`, `hipHostFree`, `hipGetErrorString`). Avoids `hipGetDeviceProperties` (whose struct layout changes across ROCm releases) and deprecated `hipCtxCreate`.
- **Single-file dual kernels (64-bit nibble DFA + fused scan):** `cuda/gpurustc_kernels.cu` has zero inline PTX and zero warp-32 intrinsics (`__shfl`/`__ballot`/`__syncwarp`), so `hipcc --genco -O3 -x hip -D__HIP_PLATFORM_AMD__` compiles it directly to `cuda/gpurustc_kernels.hsaco` (`1,277,576 B` on `gfx1100`). Wave 3 (`4d49abb`) packs the DFA monoid into a 36-bit nibble-encoded `uint64_t` (`0` scratch spills, `18`/`32` VGPRs) and fuses Pass 3+4 into `k_dfa_apply_and_brace_scan` while keeping legacy entry points for existing CUDA `fatbin` compatibility.
- **Resident POSIX loader (`RTLD_NODELETE`, no `dlclose`):** `unix_loader.rs` keeps `dlopen`'d driver libraries (`libcuda.so.1`, `libamdhip64.so` / `.so.7` / `.so.6` / `.so.5`) resident until process exit so ROCm/HSA/WSL2 `atexit` and TLS destructors do not segfault after `hipInit(0)` (matching Windows `LoadLibraryA`).
- **Infinity-Cache chunking, VRAM scratch cache & pinned host staging:** On AMD HIP, `compile_source_gpu_e2e` defaults to `16 MiB` function-boundary chunks (`GPURUSTC_CHUNK_MB`, `0` on CUDA) reusing a single cached `(lex_ptr, cg_ptr)` VRAM buffer (`VramScratchCache`) and optional cached `hipHostMalloc` pinned host staging (`GPURUSTC_PINNED_HOST`, default `true` on HIP / `false` on CUDA, threshold `>= 262_144 B`) — cutting **500K-func RX 7900 XTX compile time by `17.4×`** (`2,062.19 ms` → **`118.45 ms`**, **`37.99M LOC/s`**!).
- **Native Linux SysV x86-64 W^X JIT:** `jit_exec_i64` (`mmap` RW → `mprotect` RX → `munmap`, zero external crates) enables live runtime execution parity in `gpurustc doctor`, `bench --verify-exec`, `run`, `bench-exec`, `mir-compile`, and all 21 real `rustc --emit=mir` unit tests on Linux x64.
- **Multi-GPU ready:** `GpuCompilerPool` and `RUSTC_WRAPPER` crate-hash GPU routing work identically across multiple AMD GPUs (`--gpus all`, `--gpus 0,1`, `GPURUSTC_GPUS`).

> **Status (`feat/amd-hip`, commit `4d49abb`):** Verified live end-to-end (`RC=0`, `97 s`, live SysV x86-64 JIT `fib(20) == 6765` + `8/8` + `sha256_mix` + `dct_sad_4x4` + all **9 CUDA repos + `Mega 9×`** byte/token-exact + `RUSTC_WRAPPER cargo check ripgrep` offload of **72 real functions**) on **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB)** with **ROCm/HIP 7.2.4** on SaladCloud (WSL2), alongside NVIDIA CUDA (`2× RTX 3090`, no regression — new bests: `100K` **`14.90 ms`** / `60.41M LOC/s`, `500K` **`75.71 ms`** / `59.44M LOC/s`), Windows x64 (`67/67`), and Linux x64 (`63/63`).

---

## Live Verification Results — AMD Radeon RX 7900 XTX (ROCm/HIP 7.2.4)

### Wave 3 (`4d49abb` — 64-bit Nibble DFA Monoid + Fused `k_dfa_apply_and_brace_scan` + Pinned Host Staging)

Tested on **SaladCloud** (`rocm/dev-ubuntu-24.04:7.2.4`, node `ef44cf36-00d3-ce5d-ace9-a6ed3c6382a2`, `HIP_CACHE_DISABLE=1`, `CARGO_INCREMENTAL=0`, cold cache, `RC=0`, `822` log lines summarized by [`scripts/summarize_amd_log.py`](../scripts/summarize_amd_log.py)):

- **GPU:** `AMD Radeon RX 7900 XTX` (`gfx1100`, 24 GB) via `libamdhip64.so`
- **Host CPU:** `Intel(R) Core(TM) i5-14600K` (20 threads visible, kernel `6.18.58.1-microsoft-standard-WSL2`)
- **Toolchain:** `HIP 7.2.53211-97f5574fe2`, `rustc 1.101.0 (4fe83d837 2026-12-22)`, `gpurustc_kernels.hsaco` (`1,277,576 B`)
- **Tests:** `cargo test --workspace` — **63 passed, 0 failed** (`39 cli + 9 codegen + 9 cuda + 3 frontend + 1 ir + 2 lexer`, 2 ignored, 0 `SIGSEGV`)
- **Live SysV x86-64 JIT & Parity Checks (`RC=0`):**
  - `gpurustc doctor`: `[OK] AMD HIP GPU 0 (AMD Radeon RX 7900 XTX) x86-64 codegen: bit-exact parity with CPU (672 B)` + `[OK] SysV x86-64 JIT exec: fib(20) == 6765`
  - `20K --backend verify --verify-exec`: `129.96 ms` (`lex=64.17 ms`, `cg=50.24 ms` @ `297.64 MB/s`), **`8/8 PASS`**
  - Real `rustc --emit=mir` live SysV JIT: `bench_hash([16, 42]) = -5720842180902144626` (`sha256_mix`), `bench_video_kernel([64, 1337]) = 98941` (`dct_sad_4x4`)
  - Real `ripgrep` corpus `--backend verify`: **`[VERIFIED byte-for-byte + stats vs CPU]`**
- **`RUSTC_WRAPPER cargo check` on `ripgrep` (`GPURUSTC_GPU_BACKEND=hip`):** offloaded **`72` real production functions (`7,236 B` x86-64)** across **7 crates**: `libc` (`36` funcs / `3,160 B`), `regex_syntax` (`14` / `1,861 B`), `memchr` (`11` / `1,130 B`), `core_detect` (`6` / `181 B`), `zmij` (`2` / `839 B`), `anyhow` (`2` / `50 B`), `scopeguard` (`1` / `15 B`).

#### AMDGPU Kernel Resources (`gfx1100`, ROCm 7.2.4, `-Rpass-analysis=kernel-resource-usage`)

| Kernel | SGPR | VGPR | Scratch (B) | LDS (B) | Spills |
| --- | ---: | ---: | ---: | ---: | ---: |
| `k_dfa_block_scan` | 18 | 18 | **0** | 5,120 | **0** |
| `k_dfa_apply_and_brace_scan` | 28 | 32 | **0** | 6,144 | **0** |
| `k_token_stats_gpu` | 26 | 14 | **0** | 4,096 | **0** |
| `k_parse_fns_gpu` | 86 | 77 | 128 | 2,048 | **0** |
| `k_mir_to_x86_64_small` | 58 | 117 | 628 | 0 | **0** |
| `k_optimize_mir_gpu` | 29 | 141 | 272 | 0 | **0** |

#### Wave 3 E2E Compile Benchmarks (`RX 7900 XTX` WSL2 vs `Intel Core i5-14600K` 20T vs `rustc 1.101.0`)

| Benchmark | `AMD RX 7900 XTX` (1× GPU, E2E) | `GPURUSTC_PROFILE=1` Breakdown | CPU Oracle (`i5-14600K` 20T) | Speedup / Notes |
| --- | ---: | --- | ---: | --- |
| **20K funcs** (cold, 180K LOC, 3.25 MB) | **40.06 ms** (`4,493.0 kLOC/s`; `lex=30.92`, `cg=9.14` @ `200.39 MB/s`) | — | 83.47 ms (`2,156.5 kLOC/s`) | **`2.08×` vs `i5-14600K`**, **`56.1×` vs `rustc -O3`** (`2,247.33 ms`), **`120.5×` vs `-O0`** (`4,828.16 ms`), `8/8 PASS` |
| **100K funcs** (cold, 900K LOC, 16.29 MB) | **50.86 ms** (`17,694.2 kLOC/s`; `lex=32.08`, `cg=18.78` @ `487.43 MB/s`) | `2ch`: `a=4.9`, `h2d=28.9`, `lk=1.9`, `ck=6.3`, `d2h=8.9 ms` | 400.14 ms (`2,249.2 kLOC/s`) | **`7.87×` vs `i5-14600K`** (**`2.28×` vs Run 4** `116.17 ms`), `8/8 PASS` |
| **100K funcs** (warm, 900K LOC, 16.29 MB) | **50.36 ms** (`17,869.8 kLOC/s`; `lex=31.26`, `cg=19.11` @ `479.15 MB/s`) | `2ch`: `a=5.3`, `h2d=28.2`, `lk=1.9`, `ck=5.7`, `d2h=9.2 ms` | 400.14 ms | Steady-state `lk=1.9 ms`, `ck=5.7 ms` |
| **500K funcs** (cold, 4.50M LOC, 81.88 MB) | **118.45 ms** (**`37,991.9 kLOC/s`**; `lex=46.10`, `cg=72.34` @ **`632.77 MB/s`**) | `6ch`: `a=7.3`, `h2d=37.9`, `lk=6.1`, `ck=18.0`, `d2h=49.1 ms` | 3,367.44 ms (`1,336.3 kLOC/s`) | **`28.43×` vs `i5-14600K`** (**`17.4×` vs Run 3** `2,062.19 ms`!), `8/8 PASS` |
| **500K funcs** (warm, 4.50M LOC, 81.88 MB) | **116.59 ms** (**`38,595.7 kLOC/s`**; `lex=44.62`, `cg=71.97` @ **`636.02 MB/s`**) | `6ch`: `a=7.4`, `h2d=36.5`, `lk=6.2`, `ck=16.9`, `d2h=49.6 ms` | 3,367.44 ms | Compute total (`lk+ck`): **`24.1 ms`** cold / **`23.1 ms`** warm! |

#### Wave-by-Wave RX 7900 XTX Progression (`500K funcs`, 4.50M LOC)

| Wave / Commit | Host CPU | `500K` E2E | Throughput | `lex_k` | `cg_k` | vs Run 3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Run 3** (`6bc3b84`, unchunked) | Ryzen 7 7800X3D | 2,062.19 ms | 2.18 MLOC/s | — | — | baseline |
| **Run 4** (`2f26cad`, 16 MiB + scratch cache) | Ryzen 7 9800X3D | 329.24 ms | 13.67 MLOC/s | 179.35 ms | 20.40 ms | **`6.26×`** |
| **Wave 3** (`4d49abb`, 64b DFA + fused + pinned) | Core i5-14600K | **118.45 ms** | **37.99 MLOC/s** | **6.1 ms** (**`29.4×`↓**) | **18.0 ms** | **`17.4×`** (warm: `116.59 ms`) |

#### All 9 Real Rust Repos + `Mega 9×` (Cold Cache, 100.00% Exact Token Parity `GPU == CPU`)

| Repository | Files | Lines | Size (MB) | Tokens (exact match) | `RX 7900 XTX` (ms / MLOC/s) | CPU `i5-14600K` (ms / MLOC/s) | Speedup vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mega_9x`** | 9,218 | 3,355,811 | 108.68 | 15,600,951 | **54.81 ms** (`61.23`) | 875.48 ms (`3.83`) | **`15.97×`** |
| **`ruff`** | 2,064 | 883,729 | 29.64 | 3,443,903 | **36.13 ms** (`24.46`) | 234.07 ms (`3.78`) | **`6.48×`** |
| **`bevy`** | 2,127 | 776,691 | 26.53 | 4,089,708 | **34.44 ms** (`22.55`) | 216.90 ms (`3.58`) | **`6.30×`** |
| **`nushell`** | 2,074 | 594,080 | 19.80 | 3,005,771 | **32.49 ms** (`18.29`) | 159.14 ms (`3.73`) | **`4.90×`** |
| **`rust-analyzer`** | 1,521 | 598,906 | 17.02 | 2,617,497 | **32.21 ms** (`18.59`) | 140.14 ms (`4.27`) | **`4.35×`** |
| **`tokio`** | 824 | 198,489 | 6.02 | 946,981 | **28.29 ms** (`7.02`) | 47.95 ms (`4.14`) | **`1.69×`** |
| **`regex`** | 227 | 162,243 | 5.34 | 992,329 | **30.43 ms** (`5.33`) | 41.84 ms (`3.88`) | **`1.37×`** |
| `ripgrep` | 105 | 58,530 | 1.90 | 288,137 | 27.59 ms (`2.12`) | 14.97 ms (`3.91`) | `0.54×` *(WSL2 floor)* |
| `serde` | 237 | 57,862 | 1.65 | 309,843 | 26.44 ms (`2.19`) | 13.62 ms (`4.25`) | `0.52×` *(WSL2 floor)* |
| `hashbrown` | 39 | 25,281 | 0.79 | 102,701 | 27.52 ms (`0.92`) | 6.30 ms (`4.01`) | `0.23×` *(WSL2 floor)* |

> **WSL2 `/dev/dxg` fixed launch floor:** On SaladCloud WSL2, every corpus run pays a constant **`~26 ms`** launch/transfer floor (`hashbrown` `0.79 MB` = `27.52 ms`, `serde` `1.65 MB` = `26.44 ms`, `ripgrep` `1.90 MB` = `27.59 ms`), while **`mega_9x` (`108.68 MB`) finishes in `54.81 ms`** (`~28.8 ms` incremental → **`~3.8 GB/s`** / `~116M LOC/s`!). On bare-metal Linux ROCm (`/dev/kfd`) without the `/dev/dxg` bridge, small repos and PCIe H2D/D2H transfers (`h2d=37.9 ms`, `d2h=49.1 ms` on 500K) drop dramatically.

---

### Prior Runs — Run 4 (`2f26cad`) & Run 3 (`6bc3b84`)

### Run 4 (`2f26cad` — Wave 1+2: SysV JIT + VRAM Scratch Cache + 16 MiB Infinity-Cache Chunking + `DfaTransSmem`)

Tested on **SaladCloud** (`rocm/dev-ubuntu-24.04:7.2.4`, node `c23098a5-e79e-625a-b964-7996e220c550`, `HIP_CACHE_DISABLE=1`, `CARGO_INCREMENTAL=0`, GPU run before CPU):

- **GPU:** `AMD Radeon RX 7900 XTX` (`gfx1100`, 24 GB) via `libamdhip64.so`
- **Host CPU:** `AMD Ryzen 7 9800X3D 8-Core Processor` (16 threads visible, kernel `6.18.58.1-microsoft-standard-WSL2`)
- **Toolchain:** `HIP 7.2.53211-97f5574fe2`, `rustc 1.101.0 (4fe83d837 2026-12-22)`, `gpurustc_kernels.hsaco` (`1,270,744 B`)
- **Tests:** `cargo test --workspace` — **62 passed, 0 failed** (`39 cli + 9 codegen + 8 cuda + 3 frontend + 1 ir + 2 lexer`, 2 ignored, **incl. all 29 live SysV x86-64 JIT tests**, 0 `SIGSEGV`)
- **Live SysV x86-64 JIT & Parity Checks (`RC=0`):**
  - `gpurustc doctor`: `[OK] AMD HIP GPU 0 (AMD Radeon RX 7900 XTX) x86-64 codegen: bit-exact parity with CPU (672 B)` + `[OK] SysV x86-64 JIT exec: fib(20) == 6765`
  - `20K --backend verify --verify-exec`: `157.34 ms` (`lex=96.24 ms`, `cg=48.74 ms` @ `306.82 MB/s`), **`PASS: 8/8 sampled functions`**
  - Real `rustc --emit=mir` live SysV JIT: `bench_hash([16, 42]) = -5720842180902144626` (`sha256_mix`), `bench_video_kernel([64, 1337]) = 98941` (`dct_sad_4x4`)
  - Real `ripgrep` corpus `--backend verify`: **`[VERIFIED byte-for-byte + stats vs CPU]`**
- **`RUSTC_WRAPPER cargo check` on `ripgrep` (`GPURUSTC_GPU_BACKEND=hip`):** offloaded **`72` real production functions (`7,236 B` x86-64)** across **7 crates** onto RX 7900 XTX: `libc` (`36` funcs / `3,160 B`), `regex_syntax` (`14` / `1,861 B`), `memchr` (`11` / `1,130 B`), `core_detect` (`6` / `181 B`), `zmij` (`2` / `839 B`), `anyhow` (`2` / `50 B`), `scopeguard` (`1` / `15 B`).

#### Run 4 Benchmarks (`RX 7900 XTX` WSL2 vs `AMD Ryzen 7 9800X3D` 16T vs `rustc 1.101.0`)

| Benchmark | `AMD RX 7900 XTX` (1× GPU, E2E) | `GPURUSTC_PROFILE=1` Breakdown | CPU Oracle (`9800X3D` 16T) | Speedup / Notes |
| --- | ---: | --- | ---: | --- |
| **20K funcs** (cold, 180K LOC, 3.25 MB) | **52.09 ms** (`3,455.6 kLOC/s`; `lex=42.60`, `cg=9.49` @ `193.00 MB/s`) | — | 77.38 ms (`2,326.2 kLOC/s`) | **`1.49×` vs `9800X3D`**, **`43.6×` vs `rustc -O3`** (`2,269.33 ms`), **`111.7×` vs `-O0`** (`5,817.65 ms`), `PASS 8/8` |
| **100K funcs** (cold, 900K LOC, 16.29 MB) | **116.17 ms** (`7,747.2 kLOC/s`; `lex=93.77`, `cg=22.40` @ `408.66 MB/s`) | `2ch`: `alloc=2.91`, `h2d=38.84`, `lex_k=54.01`, `cg_k=6.80`, `d2h=13.60 ms` | 363.73 ms (`2,474.3 kLOC/s`) | **`3.13×` vs `9800X3D`** (**`539×` vs Run 3** `62,679 ms`), `PASS 8/8` |
| **100K funcs** (warm, 900K LOC, 16.29 MB) | **118.51 ms** (`7,594.4 kLOC/s`; `lex=97.30`, `cg=21.21` @ `431.72 MB/s`) | `2ch`: `alloc=3.12`, `h2d=37.29`, `lex_k=59.00`, `cg_k=6.51`, `d2h=12.58 ms` | 363.73 ms | Steady-state `cg_k = 6.51 ms` |
| **500K funcs** (cold, 4.50M LOC, 81.88 MB) | **329.24 ms** (**`13,668.0 kLOC/s`**; `lex=231.70`, `cg=97.54` @ **`469.33 MB/s`**) | `6ch`: `alloc=4.94`, `h2d=50.85`, `lex_k=179.35`, `cg_k=20.40`, `d2h=73.68 ms` | 2,653.83 ms (`1,695.7 kLOC/s`) | **`8.06×` vs `9800X3D`** (**`6.26×` vs Run 3** `2,062.19 ms`!), `PASS 8/8` |
| **500K funcs** (warm, 4.50M LOC, 81.88 MB) | **354.97 ms** (`12,677.0 kLOC/s`; `lex=252.14`, `cg=102.83` @ `445.16 MB/s`) | `6ch`: `alloc=4.38`, `h2d=47.50`, `lex_k=200.99`, `cg_k=20.85`, `d2h=81.24 ms` | 2,653.83 ms | Entire 4.5M-LOC x86-64 codegen kernel: **`20.40 ms`**! |

> **Key profiling insight (`GPURUSTC_PROFILE=1`):** On `500K` (4.5M LOC), AMD RX 7900 XTX executes the **entire x86-64 codegen kernel in `20.40 ms`** (only `6.2%` of wall time!), while `lex_k=179.35 ms` (`54%`), `d2h=73.68 ms` (`22%`), and `h2d=50.85 ms` (`15%`) dominate under WSL2 `/dev/dxg`. Optimizing `k_dfa_*` / `k_find_fn_spans_ordered` for AMD Wave32 + pinned async transfers (`hipHostMalloc` + `hipMemcpyAsync`) or testing bare-metal Linux ROCm (`/dev/kfd`) is the next biggest speedup lever!

---

### Previous Baseline — Run 3 (`6bc3b84`, unchunked, before Wave 1+2)

Tested on **SaladCloud** (`rocm/dev-ubuntu-24.04:7.2.4`, node `87376480-03a0-3655-918f-c7615929e299`, `AMD Ryzen 7 7800X3D` 16T, WSL2 `6.18.58.1`, `HIP_CACHE_DISABLE=1`, `CARGO_INCREMENTAL=0`, GPU run before CPU):

- `20K`: **47.52 ms** (`3,787.8 kLOC/s`) vs `86.73 ms` CPU (`1.83×`), `3,603.93 ms` `rustc -O3` (`75.8×`), `6,560.62 ms` `rustc -O0` (`138.1×`).
- `100K`: `62,679.47 ms` (`lex=62,653.70 ms` WSL2 stall; `cg=25.77 ms` @ `355.22 MB/s`) vs `399.18 ms` CPU.
- `500K`: `2,062.19 ms` (`2,182.1 kLOC/s`; `lex=194.59 ms`, `cg=1,867.60 ms`) vs `3,087.54 ms` CPU (`1.50×`).
- `ripgrep` corpus: `1,570.04 ms` vs `18.77 ms` CPU (previously compared `k_token_stats_gpu` `288,137` against `tokens_from_states` `304,394`; resolved in `2f26cad` by unifying CPU corpus stats on `dfa_token_stats` and passing `--backend verify` byte-for-byte + stats exact!).

> **Note on 9-repo corpus table & `SGPR`/`VGPR`/`Scratch`:** In Run 4, `vast_amd_test.sh --full-cuda-suite` successfully cloned & ran all 9 CUDA repos + `mega_9x` (`RC=0`, `LINES=810`), though our inline SaladCloud Python log-filter had an off-by-one (`lines[i+3]` vs `lines[i+4]`) so those 10 summary rows were omitted from the 56-line portal buffer. Run 5 on a different SaladCloud node (`1c0274f9`) stalled during cloning/execution and was stopped & deleted promptly to conserve credits.

### Issues Found & Fixed on Live ROCm 7.2.4

1. **`8ee208a` — `hipcc --genco` header guard:** ROCm 7.2.4 `clang++ --cuda-device-only -x hip` did not predefine `__HIP_PLATFORM_AMD__`, causing `<hip/hip_runtime.h>` to be skipped. Guarded on `defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)` (defining `__HIP_PLATFORM_AMD__` if absent) and passed `-D__HIP_PLATFORM_AMD__` in `scripts/build_hip_kernels.sh` and `cuda/build_hip_kernels.ps1`.
2. **`6bc3b84` — `dlclose()` exit `SIGSEGV`:** Calling `dlclose()` on `libamdhip64.so` in `DynLib::drop` after `hipInit(0)` caused `gpurustc-cuda` tests to pass `7/7` and then crash with `SIGSEGV` (signal 11) on process exit under ROCm 7.2.4 + WSL2. Added `RTLD_NODELETE` (`0x1000` on Linux), removed `Drop`/`dlclose()`, and added `libamdhip64.so.7` candidate paths.
3. **`2f26cad` — `500K` VRAM/cache cliff & Linux JIT parity:** Added reusable `VramScratchCache`, `16 MiB` default HIP chunking (`GPURUSTC_CHUNK_MB`), `DfaTransSmem` 12-byte LDS padding, `GPURUSTC_PROFILE=1`, `build_hip_kernels.sh --report-regs`, native Linux SysV x86-64 W^X `mmap`/`mprotect` JIT, and `--full-cuda-suite` (9 repos + `Mega 9×`).
4. **`4d49abb` — 64-bit nibble DFA monoid & fused Pass 3+4:** Replaced `DfaTrans`/`DfaTransSmem` structs with a 36-bit nibble-packed `uint64_t` monoid (eliminating all AMDGPU scratch spills on `k_dfa_block_scan` and `k_dfa_apply_and_brace_scan`), fused Pass 3+4 into `k_dfa_apply_and_brace_scan` (cutting `500K` `lex_k` **`29.4×`**: `179.35 ms → 6.1 ms`), added cached `hipHostMalloc` pinned staging (`GPURUSTC_PINNED_HOST`), and added locally tested [`scripts/summarize_amd_log.py`](../scripts/summarize_amd_log.py).

---

## Supported AMD GPUs (ROCm / HIP)

| Generation | Typical Cards | Offload Target (`gfx`) | Notes |
| --- | --- | --- | --- |
| **CDNA 1 / 2 / 3** | Instinct MI100 / MI210 / MI250X / **MI300X** | `gfx908`, `gfx90a`, `gfx942` | Best datacenter target on Vast.ai Linux |
| **RDNA 2** | RX 6800 / 6800 XT / 6900 XT / 6950 XT | `gfx1030`, `gfx1031`, `gfx1032` | Supported on Linux ROCm & Windows HIP |
| **RDNA 3** | RX 7800 XT / **7900 XT / 7900 XTX** | `gfx1100`, `gfx1101`, `gfx1102` | Great consumer target on Vast.ai |
| **RDNA 4** | RX 9070 / 9070 XT | `gfx1200`, `gfx1201` | Requires newer ROCm toolchain |

Desktop 2-CU Ryzen 7000/9000 iGPUs (`gfx1036`) are not targeted — they are slower than the host CPU and unsupported by AMD HIP on Windows.

---

## Quick Start on a Rented Vast.ai AMD ROCm Instance

Rent any Linux instance with an **AMD Instinct MI300X / MI210 / MI250X** or **Radeon RX 7900 XTX** using a ROCm Docker image (e.g. `rocm/dev-ubuntu-24.04` or `rocm/pytorch`), then run:

```bash
git clone -b feat/amd-hip https://github.com/danusha2345/gpurustc.git
cd gpurustc
chmod +x scripts/vast_amd_test.sh scripts/build_hip_kernels.sh
./scripts/vast_amd_test.sh
```

Optional flags:
- `./scripts/vast_amd_test.sh --all-archs` — build a multi-arch `.hsaco` bundle covering every `gfx` target supported by the installed `hipcc`.
- `./scripts/vast_amd_test.sh --corpus /path/to/rust-repo` — also run cold-cache corpus lexing on CPU vs 1× AMD GPU vs all AMD GPUs.

---

## CLI & Environment Variables

```bash
# Force AMD HIP backend
./target/release/gpurustc doctor
./target/release/gpurustc bench --funcs 100000 --backend hip --gpus all
./target/release/gpurustc bench --funcs 20000 --backend verify --gpu-backend hip --gpus all

# Force NVIDIA CUDA backend
./target/release/gpurustc bench --funcs 100000 --backend cuda --gpus all

# Auto mode (tries CUDA first, then AMD HIP, then CPU fallback)
./target/release/gpurustc bench --funcs 100000 --backend auto

# Cargo RUSTC_WRAPPER on AMD ROCm
export RUSTC_WRAPPER="$(pwd)/target/release/gpurustc"
export GPURUSTC_MIR_OFFLOAD=1
export GPURUSTC_GPU_BACKEND=hip
cargo check
```

| Environment Variable | Values | Purpose |
| --- | --- | --- |
| `GPURUSTC_GPU_BACKEND` | `auto` (default), `cuda`, `hip` | Select preferred GPU vendor for `auto`/`gpu`/`verify` and `RUSTC_WRAPPER` |
| `GPURUSTC_HIP_KERNEL_PATH` | `/path/to/gpurustc_kernels.hsaco` | Override AMD HIP `.hsaco` path |
| `GPURUSTC_KERNEL_PATH` | `/path/to/gpurustc_kernels.fatbin` | Override NVIDIA CUDA `.fatbin`/`.ptx` path |
| `GPURUSTC_GPUS` | `auto`, `all`, `0`, `0,1` | Select GPU device indices |
| `GPURUSTC_CHUNK_MB` | `16` (HIP default), `0` (CUDA default) | Function-boundary chunk size in MiB for VRAM scratch reuse |
| `GPURUSTC_PINNED_HOST` | `1`/`0` (default `1` on HIP, `0` on CUDA) | Use cached `hipHostMalloc` pinned host staging (`>= 262,144 B`) |
| `GPURUSTC_PROFILE` | `0`, `1` | Print per-stage `alloc`/`h2d`/`lex_k`/`cg_k`/`d2h` timings |
| `ROCM_PATH` / `HIP_PATH` | `/opt/rocm` | Optional custom ROCm/HIP install prefix |
