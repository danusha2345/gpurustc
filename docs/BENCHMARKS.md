# gpurustc Benchmarks & Wave History

All reference NVIDIA wave-by-wave measurements below were collected on the same bare-metal multi-GPU workstation so wave-by-wave progress is directly comparable, supplemented in `v1.2.0` by live cross-architecture sweeps across **AMD RDNA 3/4** and **NVIDIA Blackwell**:

- **Reference bare-metal GPUs:** `1×` and `2×` NVIDIA GeForce RTX 3090 (24 GB VRAM each, Ampere `sm_86`)
- **Additional `v1.2.0` verified GPUs:** AMD Radeon RX 7800 XT (`gfx1101`, RDNA 3), AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4), AMD Radeon RX 7900 XTX (`gfx1100`, RDNA 3), NVIDIA GeForce RTX 5090 (`sm_120`, Blackwell) — full details in [AMD_HIP.md](AMD_HIP.md)
- **Host CPUs:** AMD Ryzen 9 7950X (16C/32T, Windows x64), Ryzen 7 7700X / 7700 / 9800X3D, Ryzen 9 3900X, Core i5-14600K, Core i7-6700K
- **Baseline `rustc`:** `rustc 1.100.1` / `1.101.0` (Windows & Linux x64), `rustc 1.99.1` (`nushell` pin), and `rustc 1.85.1` (Linux release container)
- **Kernel modules:** Universal `cuda/gpurustc_kernels.fatbin` (`sm_75`..`sm_120` SASS + `compute_75` PTX fallback) & `cuda/gpurustc_kernels.hsaco` (AMD ROCm/HIP)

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
| `v1.0.0` | **41.60M LOC/s** (`752.9 MB/s`) | 100K funcs (`21.64 ms`) / 20K funcs (`4.76 ms`, `37.81M LOC/s`) | 2-pass GPU VRAM code compaction (`k_compact_code_*`, 8.3× less PCIe D2H: `92.8 MB` → **`11.20 MB`**), zero-sized closure combinator inlining + `f32`, built-in `bench --compare-rustc` (**786.1×** vs `rustc -O3`, **1,821.3×** vs `rustc -O0`) |
| `v1.1.0` | **60.32M LOC/s** (`1,091.8 MB/s`) | 100K funcs (`14.92 ms` on 2× GPU) / 500K funcs / 4.5M LOC (`77.48 ms`, `58.08M LOC/s`) | Multi-GPU `GpuCompilerPool` (`--gpus auto\|all\|0,1`), `--verify-exec` Win64 JIT runtime parity across all GPUs, crate-hash GPU routing in `RUSTC_WRAPPER`, **148.83M LOC/s** (`47.7×` vs Ryzen 9 7950X) on **3.34M LOC** 9-project mega-corpus |
| `v1.2.0` | **76.09M LOC/s** (`1,384.5 MB/s`) | 100K funcs (`13.76 ms` PTX / `14.61 ms` fatbin on 2× 3090) / 500K funcs (`59.14 ms` PTX / `60.91 ms` fatbin) | **Dual NVIDIA CUDA + AMD HIP/ROCm backend**, native Linux SysV x86-64 W^X JIT, Wave 4 32-bit coalesced 64-bit DFA + fused corpus/brace kernels (`-50%` corpus VRAM), AMDGPU zero-scratch LDS MIR optimizer (`141 → 32 VGPR`), async streams + batched D2H overlapped with parallel CPU name extraction. Verified live on **5 GPUs** (RX 7800 XT, RX 9070 XT, RX 7900 XTX, RTX 5090 `949.8×` vs `-O3`, 2× RTX 3090) |
| **Wave 5A** (`00b43d4`) | **`111.68M LOC/s`** (**`2,033.2 MB/s`**) | `1M` funcs / `9.0M LOC` (**`80.59 ms`** on 2× 3090) / `500K` (**`46.30 ms`** 2×, **`53.76 ms`** 1×) | Adaptive host RAM budget (`ram_budget.rs`), `+12.5%` VRAM scratch headroom, `12 MiB` CUDA auto-chunking (`> 24 MiB`, keeps L2/TLB & driver DMA ring hot), parallel 16-thread direct-buffer corpus loader (`ruff` CLI **`-19.3%..-20.5%`**), opt-in `HostRegister` & 2-stream pipeline (`8/8 PASS`) |
| **Wave 5B** (`a1f23cd`) | **`110.07M LOC/s`** (**`2,003.9 MB/s`**) | `100K` (**`12.98 ms`** 2×, **`17.57 ms`** 1×) / `500K` (**`45.55 ms`** 2×) / `12-crate` wrap (**`2.41 s`** vs `3.41 s`) | Warm persistent GPU daemon (`gpurustc daemon start\|status\|stop`, detached Windows `CreateProcessW` `bInheritHandles=FALSE`), adaptive LRU RAM codegen cache (`min(10% free RAM, 2 GiB)`), tiny-crate CPU router, **`5.9×` smaller `.gpurustc.obj`**, exact single-shot alloc fix (`100K` regression removed), **`1,200/1,200` COFF symbol byte parity** |
| **Wave 6 + Wave 7** (`main`) | **`125.07M LOC/s`** (**`2,277.2 MB/s`**) | `1M` funcs / `9.0M LOC`: x86-64 **`71.96 ms`** (`125.1M`) / RV32IMAC **`84.61 ms`** (`106.4M`) / Thumb-2 **`88.34 ms`** (`101.9M`) on 2× 3090 | `-O2`-tier MIR optimizer (leaf inlining, pow2 `Div`/`Rem`, `Rotr32`, CSE/GVN, CFG simplify, MMIO-safe LICM), leaf FP omission + 3-op `LEA` (`1M` output `96 → 80 MB`, **`+13.6%`** vs W5B), `1.51×–3.50×` faster runtime vs `rustc -O0`; embedded **RISC-V `RV32IMAC` & ARM Cortex-M `Thumb-2`** GPU kernels + ELF32 `.o` (`rust-lld` `EXIT=0`) + MCU emulator (`81/81` tests) |

### Wave 6 & Wave 7 — `-O2` Optimizer, x86-64 Peepholes & Embedded MCU Targets (`2× RTX 3090`, `CUDA_CACHE_DISABLE=1`)

Measured live on `epyc-windows` (`2× NVIDIA GeForce RTX 3090`, bare-metal Windows, `CUDA_CACHE_DISABLE=1`, locked via `C:\Temp\epyc_gpu_bench.lock`, `LOCK_RELEASED=OK`).

#### Multi-ISA GPU Throughput & Parity (`100K` / `500K` / `1M` Funcs, 100% VRAM E2E)

| Target ISA | `10K` `--backend verify` | `100K` `1× / 2×` GPU | `500K` `1× / 2×` GPU | `1M` (`9.0M LOC`) `1×` GPU | `1M` (`9.0M LOC`) `2×` GPU (Code Out) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`win64` (x86-64, W6)** | **PASS (`8/8`)** | `17.24 / 12.47 ms` (`52.2M / 72.2M`) | `51.60 / 41.34 ms` (`87.2M / 108.9M`) | `94.93 ms` (`94.81M`) | **`71.96 ms` (`125.07M`, `2,277.15 MB/s`, `80 MB`)** |
| **`riscv32imac` (RV32IMAC)** | **`[VERIFY-MCU-EMU] PASS`** | `28.63 / 23.67 ms` (`31.4M / 38.0M`) | `64.22 / 64.32 ms` (`70.1M / 70.0M`) | `110.78 ms` (`81.24M`) | **`84.61 ms` (`106.37M`, `1,936.61 MB/s`, `80 MB`)** |
| **`thumbv7em` (Thumb-2)** | **`[VERIFY-MCU-EMU] PASS`** | `28.02 / 23.35 ms` (`32.1M / 38.5M`) | `64.18 / 53.32 ms` (`70.1M / 84.4M`) | `110.76 ms` (`81.26M`) | **`88.34 ms` (`101.88M`, `1,854.83 MB/s`, `96 MB`)** |

Leaf frame-pointer omission (`!has_call && n_spills == 0`) and 3-operand `LEA` peepholes (`*3`/`*5`/`*9`, `r12`/`r13` SIB/disp8 rules) shrank `1M` x86-64 emitted code from `96 MB` to **`80 MB`**, improving `1M` `2× RTX 3090` throughput by **`+13.6%`** over Wave 5B (`81.77 ms` → **`71.96 ms`**). Both MCU backends (`k_mir_to_riscv32` and `k_mir_to_thumbv7m`) achieved GPU↔CPU byte-exact parity and passed instruction-level RV32IMAC/Thumb-2 emulation (`8` sample funcs × `3` inputs).

#### Wave 6 Runtime Benchmarks (`gpurustc -O0/-O1/-O2` vs `rustc -O0/-O1/-O2/-O3`, RTX 3090 JIT)

All outputs verified bit-exact vs `rustc` (`dct_energy_4x4=472`, `sad_4x4=1004`, `bench_hash=-5720842180902144626`, `fib(30)=832040`):

| Kernel | `gpurustc -O0` | `gpurustc -O1` | `gpurustc -O2` | Code Size (`-O0 → -O1/-O2`) | `rustc -O0` | `rustc -O1 / -O2 / -O3` | Best `gpurustc` vs `rustc -O0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dct_energy_4x4`** (`200K` iters) | `0.051 us` | **`0.046 us`** | `0.049 us` | `28,704 → 25,584 B` (`-10.9%`) | `0.088 us` | `0.035 / 0.031 / 0.022 us` | **`1.91×` faster** (`-O1`) |
| **`sad_4x4`** (`200K` iters) | `0.027 us` | **`0.026 us`** | `0.028 us` | `28,704 → 25,584 B` (`-10.9%`) | `0.086 us` | `0.012 / 0.012 / 0.010 us` | **`3.31×` faster** (`-O1`) |
| **`bench_hash`** (`sha256_mix`, `20K`) | **`4.979 us`** | `4.982 us` | `5.351 us`\* | `15,616 → 14,176 B` (`-9.2%`) | `7.517 us` | `3.553 / 3.558 / 3.482 us` | **`1.51×` faster** (`-O1`) |
| **`fib(30)`** (`200K` iters) | **`0.008 us`** | **`0.008 us`** | **`0.008 us`** | `1,632 → 128 B` (VRAM E2E) | `0.028 us` | `0.003 / 0.003 / 0.003 us` | **`3.50×` faster** (`-O1`/`-O2`) |

_\*On the 64-round `sha256_mix` loop, `-O2` LICM hoists loop-invariant constants across the loop body, slightly increasing live register pressure against the simple allocator (`5.351` vs `-O1` `4.982 us/iter`). Code size shrinks `-9.2%`–`-10.9%` at both `-O1` and `-O2`._

#### Wave 7 Embedded MCU Firmware Comparison (`examples/mcu_firmware.rs` & Real HAL Crates)

| Workload / Target | `gpurustc -O2` | `rustc -O0` | `rustc -O2` | `rustc -Os` | Notes / `rust-lld` Link |
| --- | ---: | ---: | ---: | ---: | --- |
| **`examples/mcu_firmware.rs` — RV32IMAC** (5 funcs) | **`518 B`** (`0 B .rodata`) | `1,630 B` (`3.15×` larger) | `1,144 B` (`120 B .text` + `1,024 B` CRC32 LUT)\* | `128 B` | `rust-lld -flavor gnu` **`EXIT=0`** |
| **`examples/mcu_firmware.rs` — Thumb-2** (5 funcs) | **`592 B`** (`0 B .rodata`) | `1,578 B` (`2.67×` larger) | `1,230 B` (`166 B .text` + `1,024 B` CRC32 LUT)\* | `174 B` | `rust-lld -flavor gnu` **`EXIT=0`** |
| **`stm32f4xx-hal`** (`thumbv7em-none-eabihf`, `stm32f405` dev) | **`910` real funcs** (`31,715 B` `.text`, `176,105 B` `.o`, `113.16 ms`) | `19.58 s` stock `rustc` vs `21.30 s` wrapped | — | release `--example blinky` (`stm32f401`): `12.87 s`, `688 B` Flash / `4 B` RAM | `stm32f4.gpurustc.o` (`679` funcs, `24,506 B` w/ align) & `stm32f4xx_hal.gpurustc.o` (`92` funcs, `3,458 B`): **`rust-lld EXIT=0`** |
| **`rust-embedded/riscv`** (`-p riscv`, `riscv32imac-unknown-none-elf`) | dev `34` funcs (`476 B`, `22.21 ms`); rel **`59` funcs** (`riscv` `58`/`484 B` + `embedded_hal` `1`/`16 B`, `6,512 B` `.o`, `24.31 ms`) | dev `4.58 s` stock vs `6.44 s` wrapped; rel `2.68 s` vs `5.05 s` | — | — | `riscv.gpurustc.o` (`33` funcs, `510 B`): **`rust-lld EXIT=0`** |

_\*LLVM auto-recognizes the CRC32 loop in `examples/mcu_firmware.rs` at `-O2` and emits a `1,024 B` `.rodata..L.crctable` lookup table counted in `llvm-size` `text`; pure `.text` is `120 B` (RV32) / `166 B` (Thumb-2) vs `gpurustc -O2` `518 B` / `592 B` (`0 B` `.rodata`). Per-function `llvm-objdump -t` (RV32 / Thumb-2, `gpurustc -O2` vs `rustc -Os`): `pid_step_q8` `96/22 B` · `106/22 B`, `crc32_step` `218/26+1024/34 B` · `252/26+1024/38 B`, `gpio_set_mask` `32/16 B` · `46/18 B`, `adc_clamp_scale` `56/26 B` · `68/22 B`, `fib_mcu` `114/30 B` · `116/78/34 B`. **Known minor gap:** CPU `thumbv7m.rs` hoists entry-block `Param` (`r0..r3`) captures into the prologue to prevent `r1` clobbering on unstripped `-O0` `rustc` MIR; GPU `k_mir_to_thumbv7m` does not yet mirror that hoist (unaffected after `strip_64bit_norm_for_mcu` and on `gpurustc-frontend`, where all `Param`s are consecutive at entry)._

### Wave 5B — Warm GPU Daemon & Adaptive RAM LRU Cache (`2× RTX 3090`, 12 Real `rustc` Crates, 1,200 Funcs)

Measured live on `epyc-windows` (`CUDA_CACHE_DISABLE=1`, `C:\Temp\epyc_gpu_bench.lock`, 2 full repeats A & B, `GPURUSTC_CPU_THRESHOLD_FUNCS=0` so cold daemon compiles every crate on GPU):

| Mode | Wall-Clock (Repeat A / B) | Summed `codegen_ms` (A / B) | Total `.gpurustc.obj` Size | Parity & Cache Stats |
| --- | ---: | ---: | ---: | --- |
| **No Daemon (`GPURUSTC_DAEMON=0`)** | `3,413.7 / 3,398.8 ms` | `7.826 / 7.874 ms` | `1,039,968 B` (stride-padded) | Cold `cuInit` + `.fatbin` load on every crate |
| **Warm Daemon — Cold GPU** | **`2,415.4 / 2,414.4 ms`** (**`1.41×`**) | `9.952 / 9.835 ms` *(incl. IPC)* | **`175,854 B`** (**`5.91×` smaller!**) | `12` GPU jobs, `1,200` cached funcs (`219 KB` RAM) |
| **Warm Daemon — Warm RAM Cache** | **`2,413.1 / 2,402.9 ms`** (**`1.42×`**) | **`0.973 / 0.967 ms`** (**`8.1×`**) | **`175,854 B`** (**`5.91×` smaller!**) | **`1,200/1,200` hits**, `0` new GPU launches, **`12×4` SHA-256 & `1,200/1,200` `.text` sym parity!** |

Single-shot `100K` headroom fix verified on `epyc-windows` (`add_headroom=false` when `≤ 24 MiB`):
- **`100K` `1× RTX 3090`:** `BASE 17.39 ms` vs **`W5B 17.57 ms`** (`+0.18 ms`, down from `+0.89 ms`)
- **`100K` `2× RTX 3090`:** `BASE 12.68 ms` vs **`W5B 12.77–12.98 ms`** (`500K 1G`: `54.24 ms`, `500K 2G`: `45.55 ms`, `1M 2G`: `81.77 ms` / `110.07M LOC/s` / `8/8 PASS`)

### Wave 5A — 3-Round Alternating A/B Median (`v1.2.0` vs Wave 5A Defaults on `2× RTX 3090`, 191.5 GiB RAM)

Measured in 3 alternating rounds (`BASE → W5A`, `W5A → BASE`, `BASE → W5A`, `CUDA_CACHE_DISABLE=1`, pure defaults with zero tuning env overrides, idle pre-check `47.4°C / 47.6°C @ 210 MHz`, locked via `C:\Temp\epyc_gpu_bench.lock`, **`8/8 PASS`**):

| Workload | `v1.2.0` BASE (R1, R2, R3) | BASE Median | `Wave 5A` Defaults (R1, R2, R3) | W5A Median (Throughput) | Delta |
| --- | --- | ---: | --- | ---: | ---: |
| **`100K` (`1× 3090`)** | `17.58, 17.72, 17.49 ms` | `17.58 ms` (`51.19M`) | `18.47, 18.56, 18.39 ms` | `18.47 ms` (`48.74M`) | `0.95×` (`+0.89 ms`)\* |
| **`100K` (`2× 3090`)** | `12.49, 12.95, 12.86 ms` | `12.86 ms` (`69.98M`) | `13.29, 13.26, 13.06 ms` | `13.26 ms` (`67.90M`) | `0.97×` (`+0.40 ms`)\* |
| **`500K` (`1× 3090`)** | `79.29, 78.86, 80.21 ms` | `79.29 ms` (`56.75M`) | `53.76, 53.76, 54.12 ms` | **`53.76 ms` (`83.70M`, `1,523 MB/s`)** | **`1.47×` (`-32.2%`)** |
| **`500K` (`2× 3090`)** | `55.37, 53.16, 53.16 ms` | `53.16 ms` (`84.65M`) | `45.35, 48.71, 46.30 ms` | **`46.30 ms` (`97.18M`, `1,768 MB/s`)** | **`1.15×` (`-12.9%`)** |
| **`1M` (`2× 3090`, 9M LOC)** | `100.78, 100.72, 100.09 ms` | `100.72 ms` (`89.36M`) | `81.46, 80.59, 80.34 ms` | **`80.59 ms` (`111.68M`, `2,033 MB/s`)** | **`1.25×` (`-20.0%`)** |
| **`ruff` corpus (`1× 3090`)** | GPU `3.87 ms` / wall `234.60 ms` | `234.60 ms` wall | GPU `3.97 ms` / `io_read 16.51 ms` | **`186.52 ms` wall** (`222.46M`) | **`-48.08 ms` (`-20.5%` wall)** |
| **`ruff` corpus (`2× 3090`)** | GPU `2.90 ms` / wall `283.30 ms` | `283.30 ms` wall | GPU **`2.78 ms`** / `io_read 17.37 ms` | **`228.51 ms` wall** (**`317.42M`**) | **`-54.79 ms` (`-19.3%` wall)** |

_\*In Wave 5A, single-shot `≤ 24 MiB` (`100K`) carried `+12.5%` VRAM headroom (`+0.40–0.89 ms`); Wave 5B disables headroom for single-shot calls, bringing `100K` back to `17.57 ms` (`1G`) / `12.77–12.98 ms` (`2G`). On Windows WDDM, `cuMemHostRegister_v2` (`GPURUSTC_HOST_REGISTER=1`) serialized multi-GPU threads (`1M`: `119.29 ms` vs `93.83 ms`) and 2-stream overlap (`GPURUSTC_PIPELINE=1`) lost `16–19 ms` to L2/queue contention (`500K 1G`: `74.19 ms` vs `57.36 ms`), so both remain opt-in._

### `v1.2.0` Wave 4 — Cross-Vendor 5-GPU Summary (AMD RDNA 3/4 + NVIDIA Ampere & Blackwell)

![gpurustc Wave 4 — AMD RDNA 3/4 & NVIDIA Blackwell Benchmarks](benchmarks_amd_hip.png)

| GPU (Arch / Environment) | Host CPU | `20K` Cold (vs `rustc -O3`) | `100K` (ms / MLOC/s) | `500K` (ms / MLOC/s / vs CPU) | `Mega 9×` (3.36M LOC) |
| --- | --- | ---: | ---: | ---: | ---: |
| **AMD RX 7800 XT** (`gfx1101`, RDNA 3, WSL2) | Ryzen 7 7700X (16T) | **16.18 ms** (`148.6×`) | **38.35 ms** (`23.47M`) | **95.54 ms** (`47.10M` / **`32.2×`**) | **76.76 ms** (`43.72M`, **`11.78×`**) |
| **AMD RX 9070 XT** (`gfx1201`, RDNA 4, WSL2) | Ryzen 7 7700 (16T) | **19.83 ms** (`113.6×`) | **37.49 ms** warm (`24.01M`) | **93.36 ms** (`48.20M` / **`33.5×`**) | **79.27 ms** (`42.34M`, **`10.80×`**) |
| **AMD RX 7900 XTX** (`gfx1100`, RDNA 3, WSL2) | i5-14600K / 3900X | **26.98 ms** (`144.4×`, W4) | **50.36 ms** (W3) / `56.13 ms` | **116.59 ms** (`38.60M`, W3) / `128.72 ms` (`46.2×`, W4) | **54.81 ms** (`61.23M`, **`15.97×`**, W3) |
| **NVIDIA RTX 5090** (`sm_120`, Blackwell, WSL2) | Core i7-6700K (8T) | **4.95 ms** (**`949.8×`**) | **21.42 ms** warm (`42.02M`) | **90.11 ms** warm (`49.94M` / **`66.3×`**) | **23.27 ms** (**`144.22M`**, **`65.71×`**) |
| **2× NVIDIA RTX 3090** (`sm_86`, bare-metal) | Ryzen 9 7950X / EPYC | **4.33 ms** (**`854.8×`**) | **13.76 ms** (**`65.39M`**) | **59.14 ms** (**`76.09M`**) | **19.57 ms** (**`170.64M`**, **`55.0×`**) |

Full per-repository breakdowns, `GPURUSTC_PROFILE=1` splits, and ROCm `VGPR`/`SGPR`/scratch metrics: [AMD_HIP.md](AMD_HIP.md).

### `v1.1.0` Cold-Cache Live Sweep (`CPU` vs `1×` vs `2×` RTX 3090 vs `rustc 1.100.1` on `AMD Ryzen 9 7950X`)

**Cold-cache methodology:** `elevated_admin=True`, cleared **`110` files** from `C:\Users\Danik\AppData\Roaming\NVIDIA\ComputeCache`, set `CUDA_CACHE_DISABLE=1` and `CARGO_INCREMENTAL=0`, ran every benchmark in a **separate fresh process**, executed **GPU BEFORE CPU** on every workload, and used fresh `rustc -O0` / `-O3` runs via `--compare-rustc` (note: Windows OS standby list flush requires an external admin tool; source files are read cold by the first GPU run before CPU). All benchmarks run the same generic zero-project-tuning pipeline (DFA monoid lexer + flat MIR + universal `sm_75..sm_120` fatbin).

| Workload | Size | `CPU gpurustc` (`Ryzen 9 7950X`) | `1× RTX 3090` | `2× RTX 3090` | Speedup / Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **20K funcs (100% VRAM E2E)** | 180K LOC (`3.25 MB`) | `88.95 ms` (`2.02M LOC/s`) | **`4.64 ms`** (`38.79M LOC/s`) | **`4.33 ms`** (`41.55M LOC/s`) | `rustc -O0`: `8,671.20 ms`, `rustc -O3`: `3,701.37 ms`; **`797.7×` (`1×`) / `854.8×` (`2×`) vs `-O3`**, **`1,868.7×` / `2,002.6×` vs `-O0`**, `[VERIFY-EXEC] PASS 8/8` |
| **100K funcs (100% VRAM E2E)** | 900K LOC (`16.29 MB`) | `450.15 ms` (`2.00M LOC/s`) | `23.08 ms` (`39.00M LOC/s`) | **`15.41 ms`** (**`58.42M LOC/s`**) | **`29.2×` vs CPU**, **`1.50×`** `2G/1G`; `11.20 MB` compacted x86-64; `[VERIFY-EXEC] PASS 8/8` |
| **500K funcs (100% VRAM E2E)** | 4.50M LOC (`81.88 MB`) | `2,970.55 ms` (`1.51M LOC/s`) | `118.96 ms` (`37.83M LOC/s`) | **`81.30 ms`** (**`55.35M LOC/s`**) | **`36.5×` vs CPU**, **`1.46×`** `2G/1G`; `56.00 MB` compacted x86-64; `[VERIFY-EXEC] PASS 8/8` |
| **20K funcs `--backend verify --gpus all`** | 180K LOC (`3.25 MB`) | — | — | Byte-for-byte + E2E verified | `[VERIFY-EXEC] PASS 8/8` on BOTH `codegen_module_multi_gpu` and `[VERIFY-E2E]` `compile_source_multi_gpu_e2e` |

Visual comparison: [benchmarks_v1_1.png](benchmarks_v1_1.png)

---

## 2. Real-World Rust Corpus Lexing & `RUSTC_WRAPPER` Offload Audits

Cold-cache `2× RTX 3090` → `1× RTX 3090` → `CPU` sweep (`AMD Ryzen 9 7950X`, `CUDA_CACHE_DISABLE=1`, zero states D2H on GPU, zero project-specific tuning):

| Corpus / Project | Size | `CPU` (`Ryzen 9 7950X`) | `1× RTX 3090` | `2× RTX 3090` | Speedup (`2×` vs CPU / `2G/1G`) & `cargo check` Offload |
| --- | --- | ---: | ---: | ---: | --- |
| **Mega 9× (all 9 repos)** | 9,188 files, 3,339,496 LOC (`109.21 MB`) | `1,076.02 ms` (`3.10M LOC/s`) | `31.68 ms` (`105.40M LOC/s`) | **`19.57 ms`** (**`170.64M LOC/s`**, `5.58 GB/s`) | **`55.0×` vs CPU**, **`1.62×`** `2G/1G`; per-shard `--backend verify --gpus all` exact\* |
| **`astral-sh/ruff`** | 2,064 files, 883,729 LOC (`29.64 MB`) | `294.76 ms` (`3.00M LOC/s`) | `9.07 ms` (`97.48M LOC/s`) | **`6.02 ms`** (**`146.79M LOC/s`**, `4.92 GB/s`) | **`49.0×` vs CPU**, **`1.51×`** `2G/1G`; `cargo check --bin ruff` (`exit=0`): **628 funcs / 76 crates** (`49,015 B .text`) |
| **`bevy`** (`bevy_math`) | 2,127 files, 776,691 LOC (`26.53 MB`) | `263.62 ms` (`2.95M LOC/s`) | `8.36 ms` (`92.85M LOC/s`) | **`5.99 ms`** (**`129.70M LOC/s`**, `4.43 GB/s`) | **`44.0×` vs CPU**, **`1.40×`** `2G/1G`; `cargo check -p bevy_math` (`exit=0`): **167 funcs / 6 crates** (`glam`: 146 funcs, `3,765 B .text`) |
| **`rust-analyzer`** | 1,521 files, 598,906 LOC (`17.02 MB`) | `166.14 ms` (`3.60M LOC/s`) | `5.48 ms` (`109.23M LOC/s`) | **`4.10 ms`** (**`146.15M LOC/s`**, `4.15 GB/s`) | **`40.5×` vs CPU**, **`1.34×`** `2G/1G`; `cargo check -p syntax -p ide-db` (`exit=0`): **260 funcs / 35 crates** (`14,648 B .text`) |
| **`nushell`** | 2,071 files, 593,479 LOC (`20.34 MB`) | `203.94 ms` (`2.91M LOC/s`) | `6.15 ms` (`96.47M LOC/s`) | **`4.49 ms`** (**`132.25M LOC/s`**, `4.53 GB/s`) | **`45.4×` vs CPU**, **`1.37×`** `2G/1G`; `cargo check -p nu-protocol -p nu-engine` (`exit=0`, `rustc 1.99.1`): **393 funcs / 38 crates** (`36,583 B .text`) |
| **`tokio`** | 824 files, 198,083 LOC (`6.20 MB`) | `61.66 ms` (`3.21M LOC/s`) | `2.32 ms` (`85.36M LOC/s`) | **`1.88 ms`** (**`105.62M LOC/s`**, `3.30 GB/s`) | **`32.8×` vs CPU**, **`1.23×`** `2G/1G`; `--features full`: **35 funcs / 4 crates** (`1,469 B .text`) |

### 5-Project Single-GPU & Cargo Offload Baseline (`1× RTX 3090`, `rustc 1.100.1`)

| Corpus / Project | Size | `1× RTX 3090` Latency | Throughput | `cargo check` Offload & Verification |
| --- | --- | ---: | ---: | --- |
| **5-project corpus (`tokio`+`regex`+`ripgrep`+`serde`+`hashbrown`)** | 1,405 files, 486,691 LOC (`15.68 MB`) | **4.78 ms** | **101.89M LOC/s** (`3.28 GB/s`) | Every project 100% `--backend verify` byte-for-byte exact; `cargo exit=0` across all 5 |
| **`ripgrep`** | 107 files, 58,541 LOC (`1.95 MB`) | **1.31 ms** | **44.53M LOC/s** (`1,486 MB/s`) | **41 funcs** across 7/33 crates (`5,089 B .text`); **72 funcs** on `rustc 1.101` Linux/HIP |
| **`tokio` + `ripgrep`** | 931 files, 256,624 LOC (`8.15 MB`) | **3.06 ms** | **83.91M LOC/s** (`2,665 MB/s`) | `tokio --features full`: **35 funcs** across 4/15 crates (`1,469 B .text`) |
| **`regex`** | 227 files, 162,243 LOC (`5.49 MB`) | **2.12 ms** | **76.61M LOC/s** (`2,593 MB/s`) | **26 funcs** (`regex_syntax` 16, `memchr` 10; `2,384 B .text`) |
| **`hashbrown`** | 39 files, 25,281 LOC (`0.81 MB`) | **0.79 ms** | **31.86M LOC/s** (`1,022 MB/s`) | **12 funcs** (`hashbrown` 9, `foldhash` 3; `592 B .text`) |
| **`serde`** | 208 files, 42,543 LOC (`1.23 MB`) | **0.88 ms** | **48.26M LOC/s** (`1,390 MB/s`) | 0 funcs (pure generic traits in `check --lib`, clean pass-through) |

_\*Note: Each GPU shard in `Mega 9×` matches the CPU DFA oracle 100% byte-for-byte; concatenated raw token counts vary slightly between 1-GPU (`15.52M`) and 2-GPU (`15.07M`) bin-packing because the 9-state byte-level DFA currently carries state across concatenated file boundaries without resetting at EOF (Wave 12 item)._

---

## 3. Real `rustc --emit=mir` GPU Codegen & Execution Benchmarks

All kernels below are compiled from real `rustc 1.100.1 --emit=mir` output and verified byte-for-byte against the CPU reference oracle (`--backend verify`):

| Benchmark / Crate | GPU Codegen Time | Runtime / Offload Result | Notes |
| --- | ---: | --- | --- |
| **`sha256_mix`** (`benchmarks/sha256_mix.rs`) | **10.16 ms** | **1.45× faster than `rustc -O0`** (`4.95 ms` vs `7.17 ms`) | Loop-weighted regalloc (11 Win64 / 9 SysV regs), bit-exact `bench_hash(16, 42)` |
| **`dct_sad_4x4`** (`benchmarks/dct_sad_4x4.rs`) | **9.57 ms** | **2.77× faster than `rustc -O0`** (`1.32 ms` vs `3.65 ms`) | Bit-exact `bench_video_kernel(64, 1337)` |
| **SROA struct (`struct Acc`)** | **0.62 ms** | Bit-exact `sroa_state_machine(16) == 389` | Scalar replacement of aggregates + loop state machine |
| **IEEE-754 `f64` (SSE2)** | **0.91 ms** | Bit-exact `addsd`/`subsd`/`mulsd`/`divsd`/`ucomisd` | NaN-safe ordered/unordered comparisons |
| **`Option` / `checked_*` MIR** | Bit-exact GPU verify | `option_checked_mix(10, 5) == 25` | Live `ripgrep` `cargo check` grew from **37 funcs** (`v0.8`) → **41 funcs** (`rustc 1.100` Win64) → **72 funcs / `7,236 B .text`** (`rustc 1.101` Linux/ROCm) across 7 crates (`libc`, `regex_syntax`, `memchr`, `core_detect`, `zmij`, `anyhow`, `scopeguard`) |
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

### Scale Compile Benchmark (20K / 100K / 500K Functions, Multi-GPU & AMD HIP)

```bash
# 20,000 functions (180K LOC)
./target/release/gpurustc bench --funcs 20000 --backend auto --verify-exec

# 100,000–500,000 functions across all detected NVIDIA or AMD GPUs
./target/release/gpurustc bench --funcs 100000 --backend auto --gpus all --verify-exec
./target/release/gpurustc bench --funcs 500000 --backend hip --verify-exec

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
