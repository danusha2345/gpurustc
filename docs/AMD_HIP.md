# AMD HIP / ROCm Backend (`v1.2.0`)

![AMD HIP & Multi-GPU Wave 8 Benchmarks](benchmarks_amd_hip.png)

`gpurustc` supports **both NVIDIA CUDA and AMD HIP/ROCm** from the exact same codebase and the exact same GPU kernel source ([`cuda/gpurustc_kernels.cu`](../cuda/gpurustc_kernels.cu)):

- **Zero compile-time SDK dependencies:** dynamically loads `libamdhip64.so` on Linux (honoring `ROCM_PATH` / `HIP_PATH`) and `amdhip64_6.dll` / `amdhip64.dll` on Windows.
- **ABI-stable across ROCm 5/6/7:** uses only stable driver-level symbols (`hipInit`, `hipGetDeviceCount`, `hipDeviceGet`, `hipDeviceGetName`, `hipSetDevice`, `hipModuleLoadData`, `hipModuleUnload`, `hipModuleGetFunction`, `hipMalloc`, `hipFree`, `hipMemcpy`, `hipModuleLaunchKernel`, `hipDeviceSynchronize`, plus optional `hipHostMalloc`/`hipHostFree`, `hipStreamCreate`/`Destroy`/`Synchronize`, `hipMemcpyAsync`, `hipMemsetAsync`, `hipGetErrorString`). Avoids `hipGetDeviceProperties` (whose struct layout changes across ROCm releases) and deprecated `hipCtxCreate`.
- **Single-file dual kernels (32-bit coalesced 64-bit DFA + fused scans + AMDGPU LDS):** `cuda/gpurustc_kernels.cu` has zero inline PTX and zero warp-32 intrinsics (`__shfl`/`__ballot`/`__syncwarp`), so `hipcc --genco -O3 -x hip -D__HIP_PLATFORM_AMD__` compiles it directly to `cuda/gpurustc_kernels.hsaco` (`1,292,344 B` on RDNA 3 `gfx1100`/`gfx1101`, `1,424,184 B` on RDNA 4 `gfx1201`). Wave 4 (`1f0c7d0`) adds 32-bit coalesced DFA loads/stores, fused `k_dfa_apply_and_token_stats` (zero global `states` buffer = **50% less corpus VRAM**), and bank-conflict-free transposed LDS in `k_optimize_mir_gpu` (`141 → 32 VGPR, 0 B scratch!`) & `k_mir_to_x86_64_small` (`117 → 37 VGPR` on RDNA 3).
- **Resident POSIX loader (`RTLD_NODELETE`, no `dlclose`):** `unix_loader.rs` keeps `dlopen`'d driver libraries (`libcuda.so.1`, `libamdhip64.so` / `.so.7` / `.so.6` / `.so.5`) resident until process exit so ROCm/HSA/WSL2 `atexit` and TLS destructors do not segfault after `hipInit(0)` (matching Windows `LoadLibraryA`).
- **Async streams, batched D2H, Infinity-Cache chunking & parallel CPU overlap:** On AMD HIP, `compile_source_gpu_e2e` defaults to `24 MiB` chunks (`GPURUSTC_CHUNK_MB`, running `100K` in 1 single shot and `500K` in 4 chunks), reuses cached VRAM + pinned host buffers (`VramScratchCache`, `GPURUSTC_PINNED_HOST`), batches `[fail_flag, compact_total, metas, starts]` onto a single async stream sync, and overlaps `compact_code` D2H DMA with multi-threaded CPU function-name extraction.
- **Native Linux SysV x86-64 W^X JIT:** `jit_exec_i64` (`mmap` RW → `mprotect` RX → `munmap`, zero external crates) enables live runtime execution parity in `gpurustc doctor`, `bench --verify-exec`, `run`, `bench-exec`, `mir-compile`, and all 21 real `rustc --emit=mir` unit tests on Linux x64.
- **Multi-GPU ready:** `GpuCompilerPool` and `RUSTC_WRAPPER` crate-hash GPU routing work identically across multiple AMD or NVIDIA GPUs (`--gpus all`, `--gpus 0,1`, `GPURUSTC_GPUS`).

> **Status (`v1.2.0` on `main`, Wave 4 — merged from `feat/amd-hip`):** Verified live end-to-end (`RC=0`, `64/64` Linux tests, `68/68` Windows tests, live SysV x86-64 JIT `fib(20) == 6765` + `8/8` + `sha256_mix` + `dct_sad_4x4` + **100% exact token parity across all 9 CUDA repos + `Mega 9×`** + `RUSTC_WRAPPER cargo check ripgrep` offload of **72 real functions / 7 crates**) across **5 distinct GPUs & 4 architectures**:
> - **AMD Radeon RX 7800 XT (`gfx1101`, RDNA 3, 16 GB)** — `20K` `16.18 ms` (`148.6×` vs `rustc -O3`), `100K` `38.35 ms`, `500K` **`95.54 ms`** (`47.10M LOC/s`, **`32.2×`** vs Ryzen 7 7700X), beats CPU on **9/10** repos (`Mega 9×` `11.78×`).
> - **AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, 16 GB)** — `20K` `19.83 ms` (`113.6×` vs `-O3`), `100K` **`37.49 ms`** warm, `500K` **`93.36 ms`** (`48.20M LOC/s`, **`33.5×`** vs Ryzen 7 7700), beats CPU on **9/10** repos (`ruff` `10.60×`, `ripgrep` `1.54×`, `serde` `1.38×`).
> - **AMD Radeon RX 7900 XTX (`gfx1100`, RDNA 3, 24 GB)** — Wave 4 verified on `gfx1100` (`20K` `26.98 ms` = `144.4×` vs `-O3`, `500K` warm `128.72 ms` = `46.2×` vs 24T Ryzen 9 3900X; Wave 3 on i5-14600K: `500K` `116.59 ms`, `Mega 9×` `54.81 ms` / `15.97×`).
> - **NVIDIA GeForce RTX 5090 (`sm_120`, Blackwell, 32 GB)** — native `sm_120` fatbin: `20K` **`4.95 ms`** (`949.8×` vs `-O3`, `1,913.4×` vs `-O0`), `100K` **`21.42 ms`**, `500K` **`90.11 ms`** warm (`lk=2.2 ms, ck=14.2 ms`), **`Mega 9×` `23.27 ms` (`144.22 MLOC/s`, `65.71×` vs CPU!)**, beats CPU on **10/10** repos.
> - **2× NVIDIA GeForce RTX 3090 (`sm_86`, bare-metal Windows EPYC)** — new all-time records with Wave 4 PTX: `100K` **`13.76 ms`** (**`65.39M LOC/s`**), `500K` **`59.14 ms`** (**`76.09M LOC/s`**, `1,384.45 MB/s`!) and rebuilt universal 7-arch Wave 4 `fatbin` (`sm_75..sm_120`, `14.58 MB`): `100K` **`14.61 ms`** (`61.58M LOC/s`), `500K` **`60.91 ms`** (`73.88M LOC/s`).

---

> **Wave 11–20 single-source kernel parity & prebuilt 8-arch `.hsaco`:** All Wave 6–20 kernels — `k_optimize_mir_gpu` (`ShrU`/`Rotr32`/`Load16`/`Store16`, zero LDS increase), **`k_mir_to_xtensa` (22nd kernel — Tensilica Xtensa LX7 / ESP32-S3, Windowed ABI, `l32r` literal pools, `1<<k` inline, `B4CONST`/`B4CONSTU` branches, `abs`, direct-`a2` returns, `beqz`/`bnez` fusion)**, `k_mir_to_riscv32` (`RV32IMAC` + `Ret2` + `MulHiU`), `k_mir_to_thumbv7m` (`Thumb-2` + `Thumb-1` `v6m` + `VFPv4-SP` `f32` + `Ret2` + `MulHiU` + Wave 16 large-leaf `r2/r3` + Wave 18 overflow-proof `th_can_short_fwd_bcn`), and Wave 16–18 `k_mir_to_x86_64` / `k_mir_to_x86_64_small` (14-reg leaf pool + ABI param pinning + `skip_reg` + `0xFFFF_FFFF → mov r32` + `movzx r32, r8/r16` + `add -128` + `test r, r` + SIB `Load64`/`Store64` + forward/backward `rel8` jumps + `NZ` flag reuse) — live in the exact same single-source [`cuda/gpurustc_kernels.cu`](../cuda/gpurustc_kernels.cu) with zero inline PTX or warp-32 intrinsics and ship prebuilt in **`cuda/gpurustc_kernels.hsaco`** (**`16,504,576 B`**, **8 AMD RDNA 2 / RDNA 3 / RDNA 4 targets**: `gfx1030`, `gfx1031`, `gfx1032`, `gfx1100`, `gfx1101`, `gfx1102`, `gfx1200`, `gfx1201`, verified via `llvm-nm` to contain all **`22/22` GPU kernels** per arch). Live AMD GPU tables below reflect the verified Wave 4 (`1f0c7d0`) SaladCloud runs; Wave 11–20 MCU/Xtensa/x86-64 kernels are ready for immediate execution on any AMD RDNA 2/3/4 host without rebuilding.

## Live Verification Results — Wave 4 (`1f0c7d0`, 5 GPUs Across RDNA 3/4, Ampere & Blackwell)

### Cross-GPU E2E Compile Summary (`1f0c7d0`, Cold / Warm Cache, `8/8 PASS` on All GPUs)

| GPU (Arch / Env) | Host CPU | `20K` Cold (ms / vs `-O3`) | `100K` (ms / MLOC/s) | `500K` (ms / MLOC/s / vs CPU) | `500K` Kernel Compute (`lk + ck`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **AMD RX 7800 XT** (`gfx1101`, WSL2) | Ryzen 7 7700X (16T) | **16.18 ms** (`148.6×`) | **38.35 ms** (`23.47`) | **95.54 ms** (`47.10` / **`32.2×`**) | `11.4 + 21.9 = 33.3 ms` (`4ch`) |
| **AMD RX 9070 XT** (`gfx1201`, WSL2) | Ryzen 7 7700 (16T) | **19.83 ms** (`113.6×`) | **37.49 ms** warm (`24.01`) | **93.36 ms** (`48.20` / **`33.5×`**) | `9.7 + 19.0 = 28.7 ms` (`4ch`) |
| **AMD RX 7900 XTX** (`gfx1100`, WSL2 W4)* | Ryzen 9 3900X (24T) | **26.98 ms** (`144.4×`) | **56.13 ms** warm (`16.04`) | **128.72 ms** warm (`34.96` / **`46.2×`**) | `14.7 + 24.1 = 38.8 ms` (`4ch`) |
| **NVIDIA RTX 5090** (`sm_120`, WSL2) | Core i7-6700K (8T) | **4.95 ms** (**`949.8×`**) | **21.42 ms** warm (`42.02`) | **90.11 ms** warm (`49.94` / **`66.3×`**) | `2.2 + 14.2 = 16.4 ms` (`1ch`) |
| **2× NVIDIA RTX 3090** (`sm_86`, bare-metal) | EPYC Windows | — | **13.76 ms** (**`65.39`**) | **59.14 ms** (**`76.09`**) | `lex=12.00 ms, cg=47.14 ms` |

*\*Note: SaladCloud nodes have varying host CPUs & PCIe generations — RX 7900 XTX W4 landed on a Zen 2 Ryzen 9 3900X host (higher WSL2/PCIe H2D+D2H overhead than the Zen 4 Ryzen 7 7700/7700X hosts used by RX 9070 XT & RX 7800 XT; on `i5-14600K` in Wave 3, RX 7900 XTX ran `500K` in `116.59 ms` warm and `Mega 9×` in `54.81 ms`).*

### Wave 4 AMDGPU Kernel Resources (ROCm 7.2.4, `-Rpass-analysis=kernel-resource-usage`)

| Kernel | `gfx1100`/`gfx1101` (RDNA 3) | `gfx1201` (RDNA 4) | Wave 3 → Wave 4 Win |
| --- | --- | --- | --- |
| `k_dfa_block_scan` | `SGPR=23 VGPR=33 Scratch=0 LDS=4096 Spill=0` | `SGPR=22 VGPR=34 Scratch=0 LDS=4096 Spill=0` | 32-bit word loads, LDS `5120 → 4096 B` |
| `k_dfa_apply_and_brace_scan` | `SGPR=25 VGPR=31 Scratch=0 LDS=4096 Spill=0` | `SGPR=25 VGPR=33 Scratch=0 LDS=4096 Spill=0` | 32-bit loads+stores, LDS `6144 → 4096 B` |
| `k_dfa_apply_and_token_stats` | `SGPR=30 VGPR=31 Scratch=0 LDS=5120 Spill=0` | `SGPR=30 VGPR=30 Scratch=0 LDS=5120 Spill=0` | **New fused corpus kernel**, 0 global `states`! |
| `k_optimize_mir_gpu` | `SGPR=29 VGPR=32 Scratch=0 LDS=20480 Spill=0` | `SGPR=29 VGPR=34 Scratch=0 LDS=20480 Spill=0` | **`VGPR 141 → 32`, `Scratch 272 B → 0 B`!** |
| `k_mir_to_x86_64_small` | `SGPR=56 VGPR=37 Scratch=464 LDS=20480 Spill=0` | `SGPR=56 VGPR=92 Scratch=464 LDS=20480 Spill=0` | **`VGPR 117 → 37` (RDNA3), `Scratch 628 → 464 B`!** |
| `k_parse_fns_gpu` | `SGPR=86 VGPR=77 Scratch=128 LDS=2048 Spill=0` | `SGPR=84 VGPR=86 Scratch=128 LDS=2048 Spill=0` | Unchanged (`Spill=0`) |

### Wave 4 — All 9 Real Rust Repos + `Mega 9×` Across 4 SaladCloud GPUs (100.00% Exact Token Parity `GPU == CPU`)

| Repository (Size / Tokens) | `RX 7800 XT` (vs 7700X) | `RX 9070 XT` (vs 7700) | `RX 7900 XTX` W4 (vs 3900X) | `RTX 5090` (vs 6700K) |
| --- | ---: | ---: | ---: | ---: |
| **`mega_9x`** (`108.68 MB`, `15,600,951t`) | **76.76 ms** (`43.72 ML/s`, **`11.78×`**) | **79.27 ms** (`42.34 ML/s`, **`10.80×`**) | **115.74 ms** (`28.99 ML/s`, **`12.71×`**) | **23.27 ms** (**`144.22 ML/s`**, **`65.71×`**) |
| **`ruff`** (`29.64 MB`, `3,443,903t`) | **22.40 ms** (`39.45 ML/s`, **`10.71×`**) | **21.85 ms** (`40.44 ML/s`, **`10.60×`**) | **60.02 ms** (`14.72 ML/s`, **`6.43×`**) | **7.16 ms** (`123.44 ML/s`, **`56.15×`**) |
| **`bevy`** (`26.53 MB`, `4,089,708t`) | **20.56 ms** (`37.78 ML/s`, **`10.65×`**) | **30.00 ms** (`25.89 ML/s`, **`7.07×`**) | **43.23 ms** (`17.97 ML/s`, **`8.23×`**) | **5.69 ms** (`136.56 ML/s`, **`65.67×`**) |
| **`rust-analyzer`** (`17.02 MB`, `2,617,497t`) | **15.91 ms** (`37.65 ML/s`, **`8.90×`**) | **16.66 ms** (`35.94 ML/s`, **`8.15×`**) | **23.75 ms** (`25.22 ML/s`, **`9.73×`**) | **3.94 ms** (**`152.09 ML/s`**, **`60.06×`**) |
| **`nushell`** (`19.80 MB`, `3,005,771t`) | **23.70 ms** (`25.07 ML/s`, **`6.88×`**) | **17.52 ms** (`33.91 ML/s`, **`8.94×`**) | **25.79 ms** (`23.03 ML/s`, **`10.34×`**) | **4.21 ms** (`140.95 ML/s`, **`63.24×`**) |
| **`tokio`** (`6.02 MB`, `946,981t`) | **11.74 ms** (`16.90 ML/s`, **`4.23×`**) | **17.96 ms** (`11.05 ML/s`, **`2.66×`**) | **19.85 ms** (`10.00 ML/s`, **`4.13×`**) | **1.91 ms** (`103.87 ML/s`, **`45.91×`**) |
| **`regex`** (`5.34 MB`, `992,329t`) | **10.93 ms** (`14.85 ML/s`, **`3.94×`**) | **16.16 ms** (`10.04 ML/s`, **`2.51×`**) | **16.97 ms** (`9.56 ML/s`, **`4.06×`**) | **1.69 ms** (`95.77 ML/s`, **`44.30×`**) |
| **`ripgrep`** (`1.90 MB`, `288,137t`) | **12.25 ms** (`4.78 ML/s`, **`1.33×`**) | **9.79 ms** (`5.98 ML/s`, **`1.54×`**) | **18.04 ms** (`3.24 ML/s`, **`1.40×`**) | **0.93 ms** (`62.63 ML/s`, **`28.12×`**) |
| **`serde`** (`1.65 MB`, `309,843t`) | **12.83 ms** (`4.51 ML/s`, **`1.11×`**) | **9.53 ms** (`6.07 ML/s`, **`1.38×`**) | **17.75 ms** (`3.26 ML/s`, **`1.28×`**) | **1.10 ms** (`52.42 ML/s`, **`20.95×`**) |
| `hashbrown` (`0.79 MB`, `102,701t`) | 12.34 ms (`0.53×` *WSL2*) | 9.38 ms (`0.69×` *WSL2*) | 16.75 ms (`0.62×` *WSL2*) | **0.68 ms** (`37.44 ML/s`, **`19.50×`**) |

> **Wave 4 WSL2 launch floor breakthrough:** With fused `k_dfa_apply_and_token_stats`, pinned host transfers, and async streams, the AMD WSL2 corpus launch floor dropped from **`~26 ms` → `~9.4 ms` on RX 9070 XT** and **`~12 ms` on RX 7800 XT**, flipping `ripgrep` (`1.90 MB`) and `serde` (`1.65 MB`) from `0.54×`/`0.52×` in Wave 3 to **`1.54×`/`1.38×`** — beating modern 16-thread Ryzen 7 CPUs on **9 out of 10** repositories!

---

## Prior Verification History — AMD Radeon RX 7900 XTX (Wave 3 / Run 4 / Run 3)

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
5. **`1f0c7d0` — Wave 4 (32-bit DFA + fused corpus stats + AMDGPU LDS + async streams):** Added 32-bit coalesced loads/stores in DFA kernels (`LDS 6144 → 4096 B`), fused `k_dfa_apply_and_token_stats` (zero global `states` buffer = 50% less corpus VRAM), bank-conflict-free transposed LDS in `k_optimize_mir_gpu` (`141 → 32 VGPR, 0 B scratch`) & `k_mir_to_x86_64_small` (`117 → 37 VGPR` on RDNA 3), async streams + `memset_zero_async` + batched D2H overlapped with parallel CPU function-name extraction, `24 MiB` HIP default chunking (`100K` in 1 shot), and [`scripts/vast_cuda_test.sh`](../scripts/vast_cuda_test.sh).

---

## Supported AMD GPUs (ROCm / HIP)

| Generation | Typical Cards | Offload Target (`gfx`) | Notes |
| --- | --- | --- | --- |
| **CDNA 1 / 2 / 3** | Instinct MI100 / MI210 / MI250X / **MI300X** | `gfx908`, `gfx90a`, `gfx942` | Supported via `--native` or `--all` on Linux ROCm |
| **RDNA 2** | RX 6800 / 6800 XT / 6900 XT / 6950 XT | `gfx1030`, `gfx1031`, `gfx1032` | Supported on Linux ROCm & Windows HIP |
| **RDNA 3** | **RX 7800 XT** / 7900 XT / **7900 XTX** | `gfx1100`, `gfx1101`, `gfx1102` | **Verified live** on ROCm 7.2.4 (`gfx1100` & `gfx1101`) |
| **RDNA 4** | RX 9070 / **9070 XT** | `gfx1200`, `gfx1201` | **Verified live** on ROCm 7.2.4 (`gfx1201`) |

Desktop 2-CU Ryzen 7000/9000 iGPUs (`gfx1036`) are not targeted — they are slower than the host CPU and unsupported by AMD HIP on Windows.

---

## Quick Start on Linux AMD ROCm (Bare-Metal, SaladCloud, or Cloud GPU)

On any Linux machine or ROCm container (`rocm/dev-ubuntu-24.04:7.2.4` or newer) with a supported AMD GPU, run:

```bash
git clone https://github.com/danusha2345/gpurustc.git
cd gpurustc
chmod +x scripts/vast_amd_test.sh scripts/build_hip_kernels.sh
./scripts/vast_amd_test.sh
```

Optional flags:
- `./scripts/vast_amd_test.sh --full-cuda-suite` — run the full 9-repository real-world Rust suite (`ruff`, `bevy`, `rust-analyzer`, `nushell`, `tokio`, `regex`, `ripgrep`, `serde`, `hashbrown`, `mega_9x`) + `RUSTC_WRAPPER` cargo offload check.
- `./scripts/vast_amd_test.sh --all-archs` — build a multi-arch `.hsaco` bundle covering every `gfx` target supported by the installed `hipcc`.
- `./scripts/vast_amd_test.sh --corpus /path/to/rust-repo` — run cold-cache corpus lexing on CPU vs 1× AMD GPU vs all AMD GPUs.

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
| `GPURUSTC_CHUNK_MB` | `24` (HIP default), `12` (CUDA `> 24 MiB`), `0` (CUDA `≤ 24 MiB`) | Function-boundary chunk size in MiB for VRAM scratch & L2/TLB reuse |
| `GPURUSTC_RAM_BUDGET_MB` | `auto` (default) or integer MiB | Adaptive per-GPU pinned host RAM cap (`15%` of free RAM, up to `2 GiB` total / `1 GiB` per GPU) |
| `GPURUSTC_PINNED_HOST` | `1`/`0` (default `1` on HIP, `0` on CUDA) | Use cached `hipHostMalloc` / `cuMemHostAlloc` pinned host staging |
| `GPURUSTC_HOST_REGISTER` | `0` (default), `1` | Opt-in zero-copy `cuMemHostRegister_v2` / `hipHostRegister` (off by default due to Windows WDDM lock contention) |
| `GPURUSTC_PIPELINE` | `0` (default), `1` | Opt-in 2-stream double-buffered chunk overlap (off by default on CUDA due to L2/queue contention) |
| `GPURUSTC_PROFILE` | `0`, `1` | Print per-stage `alloc`/`h2d`/`lex_k`/`cg_k`/`d2h` timings |
| `ROCM_PATH` / `HIP_PATH` | `/opt/rocm` | Optional custom ROCm/HIP install prefix |
