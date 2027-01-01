# gpurustc

**GPU-accelerated Rust compiler & dual NVIDIA CUDA + AMD HIP/ROCm multi-ISA codegen backend (`x86-64`, `RISC-V RV32IMAC`, `ARM Cortex-M Thumb-2`).**

![gpurustc Wave 8 — Compact (-Os) MCU Firmware & Hybrid rustc Benchmarks](docs/benchmarks_amd_hip.png)

## Why `gpurustc`? What It Gives You

Rust compilation is notoriously CPU-bound: LLVM spends most of its time sequentially lowering, optimizing, and emitting machine code function-by-function across a handful of CPU cores. Meanwhile, modern **NVIDIA and AMD GPUs** sit idle during builds with **thousands of compute cores** and **hundreds of GB/s of VRAM bandwidth**.

`gpurustc` puts your GPU to work on the massively parallel parts of Rust compilation from a **single codebase and a single `.cu` kernel file**:

- **Up to `125.07M LOC/s` (`2,277.2 MB/s`) x86-64 peak (`1M` funcs / `9.0M LOC` in `71.96 ms` W6; `74.75 ms` / `120.40M LOC/s` W8) and faster compact MCU codegen on `2× RTX 3090`:** Wave 8 (`-Os`) compiles **`1M` embedded MCU functions** at **`119.56M LOC/s` (`75.28 ms`, `2,176.7 MB/s`, `RV32IMAC`: `80 → 32 MB`, `2.50×↓`, `+12.4%` vs W7)** and **`111.73M LOC/s` (`80.55 ms`, `2,034.2 MB/s`, `Thumb-2`: `96 → 47.2 MB`, `2.03×↓`, `+9.7%` vs W7)** with 100% GPU↔CPU parity. Prior Wave 5A baseline (`111.68M LOC/s` median, `500K` `46.30 ms` 2× / `53.76 ms` 1×; `90.11 ms` `1× RTX 5090`, `93.36 ms` `1× RX 9070 XT`, `95.54 ms` `1× RX 7800 XT`; `20K` funcs in `4.33–4.95 ms` on NVIDIA / `16.18–19.83 ms` on AMD — **`114×`–`950×` faster than `rustc -O3`** and **`269×`–`2,003×` faster than `rustc -O0`**).
- **Compact (`-Os`) & Linkable MCU Firmware (`Wave 7–10B` — RISC-V `RV32IMAC` & ARM Cortex-M `Thumb-2`, verified live on `ESP32-C6-LCD-1.47`):** GPU kernels (`k_mir_to_riscv32`, `k_mir_to_thumbv7m`) emit expanded **16-bit RVC (`c.lui`, forward `c.j`/`c.beqz`/`c.bnez`, leaf early `c.ret`) / Thumb-1 (forward `b.n`/`b<cc>.n`, early `bx lr`)**, zero-spill low-reg leaf allocation, **loop-safe `last_use` live-range vreg reuse + same-block multi-read copy-coalescing (`Wave 9B–10B`)**, **countdown loop normalization, diamond common-prefix hoisting, `0 - x -> Neg`, unsigned range-check folding, 32-bit `Rotr32`, and loop-constant hoisting (`Wave 10B`)**, unsigned `DivU`/`RemU`/`Cmp*U`, `Fence`, `compact_vregs`, and **per-function `.text.<fn>` ELF32 `.o`** files with real `R_RISCV_JAL` / `R_ARM_THM_CALL` relocations for **`rust-lld --gc-sections`**. **Beating `rustc -Os` on both code size and on-chip speed:** on `examples/mcu_firmware.rs` (5 `#![no_std]` funcs), **`-Os`** shrinks **RV32IMAC `518 → 174 → 144 → 122 B` (`120 B` raw vs `rustc -Os` `128 B`, `13.4×↓` vs `-O0` `1,630 B`!)** and **Thumb-2 `592 → 312 → 164 → 132 B` (`128 B` raw vs `rustc -Os` `134 B` raw, `12.0×↓` vs `-O0` `1,578 B`!)**. On real HALs, **`stm32f4xx-hal`** (`897` embedded funcs + `13` host `litrs`) shrinks **`31,715 → 13,922 B` (`2.28×↓` pre-GC)**, and `rust-lld --gc-sections` cuts `stm32f4` `9,808 → 16 B` (`−99.84%`), `stm32f4xx_hal` `1,782 → 8 B` (`−99.55%`), `num_conv` `1,094 → 2 B` (`−99.82%`), and `riscv` `378 → 22 B` (`−94.18%`). On live **`160 MHz ESP32-C6FH4` (`Waveshare ESP32-C6-LCD-1.47`)**: (1) slim [`esp32c6_lcd_demo`](examples/esp32c6_lcd_demo/src/main.rs) (`204 B` GPU `.text`, `31,220 B` payload) passes **`5/5` parity**, matches `rustc -Os` (`pid10k`: **`3,637 vs 3,630 µs`**, `plasma55k`: **`29,629 vs 28,936 µs`**), and runs **ST7789 LCD at `~16 FPS`**; (2) full **Wi-Fi 6 + RTOS** [`esp32c6_wifi_imu_demo`](examples/esp32c6_wifi_imu_demo/src/main.rs) (`esp-radio 1.0.0-rc.0` + `esp-rtos 0.5.0` + `esp-alloc 0.12.0` + I²C IMU probe, **`489,744 B` / `5.88%` of 8 MB Flash**, `.text_gap 1,524 B`) links **9 `2× RTX 3090` kernels (`484 B` / `476 B` raw `< rustc -Os 494 B`! `crc32 32<34 B`, `rssi_bar 44<54 B`, `spectrum 60<62 B`, `pipeline 3×JAL 84<104 B`)**, passes **`9/9` on-chip parity**, beats `rustc -Os` on-chip (**`chacha4k`: `6,818 < 6,855 µs`**, **`pipe2k(3xJAL)`: `3,955 < 4,054 µs`!**), performs live 2.4 GHz AP scans (`492–513 ms`), and offloads **`567` unique funcs / `23` crates** under `RUSTC_WRAPPER`.
- **Stock `rustc` Hybrid pipeline (`N=1,000` `#![no_std]` funcs, `Wave 8`):** `rustc --emit=mir + gpurustc -Os + rust-lld` completes in **`458.4 ms` (`RV32IMAC`, `1.83×` vs `rustc -Os` `840.1 ms`, `1.10×–1.21×` vs `-O0`)** and **`477.8 ms` (`Thumb-2`, `1.69×` vs `rustc -Os` `809.6 ms`, `1.03×–1.20×` vs `-O0`)**. About **`81–82%`** (`372–392 ms`) is spent in `rustc --emit=mir` (Amdahl floor); GPU cold codegen takes **`11.2–12.2 ms`** on `2× RTX 3090` (`100%` GPU↔CPU verified on all `1,001` funcs). Higher end-to-end speedups (`2×–4×`) require nightly `-Z codegen-backend` (no MIR text serialization).
- **Multi-GPU & instant real-codebase lexing (up to `317.42M LOC/s` on `ruff`, `170.64M LOC/s` on `Mega 9×`):** generic zero-project-tuning 32-bit coalesced 64-bit DFA monoid scanner with fused `k_dfa_apply_and_token_stats` (zero global `states` VRAM buffer) + **Wave 5A parallel 16-thread direct-buffer corpus loader** (cuts `ruff` CLI wall-clock by **`-19.3%..-20.5%`**, `io_read` `16.5–17.4 ms`), scanning **9 real Rust mega-repositories (3.34M–3.36M LOC, ~109 MB)** in **`19.57 ms`** (`2× RTX 3090`, **`55.0×` vs Ryzen 9 7950X**), **`23.27 ms`** (`1× RTX 5090`, **`144.22 MLOC/s`**, **`65.71×`**), and **`54.81 ms`–`79.27 ms`** on single AMD RDNA 3/4 GPUs (WSL2).
- **Runs on official NVIDIA & AMD drivers (zero runtime SDK needed):**
  - **NVIDIA CUDA:** ships a single universal fatbin (`sm_75` Turing through `sm_120` Blackwell + `compute_75` PTX fallback) loaded dynamically via `nvcuda.dll` / `libcuda.so.1`.
  - **AMD HIP / ROCm:** compiles the exact same [`cuda/gpurustc_kernels.cu`](cuda/gpurustc_kernels.cu) to `.hsaco` (`./scripts/build_hip_kernels.sh --native|--all`) and dynamically loads `libamdhip64.so` (ROCm 5/6/7) or `amdhip64_6.dll` / `amdhip64.dll` using ABI-stable driver symbols — verified live on **RDNA 3 (`RX 7800 XT`, `RX 7900 XTX`)** and **RDNA 4 (`RX 9070 XT`)**. Details: [docs/AMD_HIP.md](docs/AMD_HIP.md).
- **`-O2`-tier MIR optimizer & faster execution than `rustc -O0` (`Wave 6`):** leaf-fn inlining, safe non-negative pow2 `Div`/`Rem`, `u32`-clean `Rotr32` idiom recognition, intra-block CSE/GVN, CFG simplification, MMIO-safe LICM, loop-weighted regalloc (11 Win64 / 9 SysV regs), leaf FP omission, and 3-op `LEA` peepholes shrink generated kernels **`-9.2%`–`-10.9%`** and run **`1.51×`–`3.50×` faster than `rustc -O0`** (`fib(30)` **`3.50×`**, `sad_4x4` **`3.31×`**, `dct_energy_4x4` **`1.91×`**, `sha256_mix` **`1.51×`** at `-O1`; `-O2` `bench_hash` `1.40×` due to LICM reg pressure).
- **Works with ANY installed Rust version:** plugs into `cargo` via `RUSTC_WRAPPER=gpurustc` (`stable`, `beta`, `nightly`, `1.85`..`1.101+`) without fragile `rustc_driver` internal ABI coupling, with automatic crate-hash GPU routing across multiple cards and seamless fallback to `rustc` for unsupported functions.
- **Warm GPU daemon + adaptive RAM LRU cache (`Wave 5B`):** `gpurustc daemon start --background` keeps CUDA/HIP contexts, `.fatbin`/`.hsaco` modules, and an adaptive `hash(MIR + ABI) → x86-64` LRU cache (`min(10% free RAM, 2 GiB)`) resident in memory (non-inheriting detached Windows `CreateProcessW`). Across **12 real `rustc` crates (1,200 functions)**, eliminates per-crate cold driver init (**`3,406 ms → 2,408 ms`, `1.41×` faster wall-clock**), cuts cache-hit codegen **`7.85 → 0.97 ms` (`8.1×`)**, compacts `.gpurustc.obj` **`5.9×`** (`1,040 KB → 176 KB`), and matches **1,200/1,200 machine-code symbols byte-for-byte** (`12×4` SHA-256 identical).

> **Current status (`main` — Wave 10B, post-`v1.2.0`):** Cross-platform (Windows x64 + Linux x64) **Multi-GPU, Multi-ISA** 100% VRAM-resident GPU compiler & `rustc --emit=mir` codegen backend supporting **`x86-64` (Win64 COFF / SysV ELF64)**, **RISC-V `RV32IMAC` (ELF32, expanded RVC incl. `c.lui` & forward short branches)**, and **ARM Cortex-M `Thumb-2` (ELF32, Thumb-1 incl. forward `b.n`/`b<cc>.n`)** on both **NVIDIA CUDA** and **AMD HIP/ROCm**, with a **warm persistent GPU daemon (`gpurustc daemon start|status|stop`) + adaptive RAM LRU codegen cache** (`hash(MIR + ABI + opt_level) → machine code`, `min(10% free RAM, 2 GiB)`). Built to be **100% universal** — zero project-specific hacks. Wave 10B **beats `rustc -Os` on both code size and on-chip `ESP32-C6` execution speed** (`mcu_firmware.rs`: RV32 `122 < 128 B`, Thumb-2 `132 B / 128 B raw < 134 B`; 9 Wi-Fi/IMU kernels: `484 B / 476 B raw < 494 B`, `chacha4k 6,818 < 6,855 µs`, `pipe2k 3,955 < 4,054 µs`). Live **Waveshare ESP32-C6-LCD-1.47** HIL demos ([`examples/esp32c6_lcd_demo`](examples/esp32c6_lcd_demo/src/main.rs) & Wi-Fi 6 + RTOS + I²C IMU [`examples/esp32c6_wifi_imu_demo`](examples/esp32c6_wifi_imu_demo/src/main.rs)), GitHub Actions CI fixed with `thumbv7em-none-eabihf` + `riscv32imac-unknown-none-elf`, and **`83/83` Windows tests, `0` warnings**. Detailed reports: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/AMD_HIP.md](docs/AMD_HIP.md).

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

> On `2× RTX 3090` (Wave 6+7, `CUDA_CACHE_DISABLE=1`, 100% VRAM E2E), **`1M` funcs (`9.0M LOC`)** finish in **`71.96 ms` (`125.07M LOC/s`, `2,277.2 MB/s`, `80 MB` x86-64, `+13.6%` vs Wave 5B)**, **`84.61 ms` (`106.37M LOC/s`, RISC-V `RV32IMAC`)**, and **`88.34 ms` (`101.88M LOC/s`, ARM Cortex-M `Thumb-2`)**; Wave 5A `ruff` corpus runs at **`317.42M LOC/s`** (`2.78 ms` GPU, CLI wall `-19.3%..-20.5%`). On SaladCloud WSL2 (`/dev/dxg`), AMD RDNA 3/4 cards (`RX 7800 XT` & `RX 9070 XT`) beat 16-thread Ryzen 7 CPUs on **9 of 10** real repositories (`ruff` **`10.7×`**, `bevy` **`10.7×`**, `rust-analyzer` **`8.9×`**, `nushell` **`8.9×`**, `ripgrep` **`1.54×`**, `serde` **`1.38×`**), while `RTX 5090` beats CPU on **10 of 10** (`rust-analyzer` **`3.94 ms` / `152.09 MLOC/s`**, `hashbrown` **`0.68 ms` / `19.50×`**). Full Wave 6+7 runtime, MCU firmware (`stm32f4xx-hal`, `rust-embedded/riscv`), and Wave 5A/4 tables: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/AMD_HIP.md](docs/AMD_HIP.md).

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
                      [Phase 3: Massively Parallel Multi-ISA Codegen (1 GPU thread / fn)]
                           │  x86-64 (leaf FP omit + 3-op LEA, 11 Win64 / 9 SysV regs)
                           │  RISC-V RV32IMAC (RVC) / ARM Cortex-M Thumb-2 (AAPCS32)
                           │  VRAM code compaction, async D2H + parallel CPU name overlap
                           ▼
                      COFF (.obj) / ELF64 (.o) / ELF32 (.o) / Win64 & SysV JIT / MCU Emulator
```

### Workspace Crates

| Crate | Purpose |
| --- | --- |
| `gpurustc-ir` | `#[repr(C)]` flat VRAM-ready IR (`Token`, `MirModule`, `MirFuncHeader`, `MirInst`, `CodegenResult`). |
| `gpurustc-lexer` | 9-state DFA monoid parallel Rust lexer, `dfa_token_stats`, and CPU reference oracle. |
| `gpurustc-frontend` | Multi-threaded two-pass Rust subset parser & GPU fn-span slice parser lowering to flat MIR. |
| `gpurustc-codegen` | `-O0/-O1/-O2` MIR optimizer (`opt.rs`), loop-weighted x86-64 regalloc & peepholes, RISC-V `RV32IMAC` (`riscv32.rs`) & ARM Cortex-M `Thumb-2` (`thumbv7m.rs`) emitters, COFF/ELF64/`ELF32` (`elf32.rs`) writers, Win64/SysV W^X JIT, and MMIO-tracking MCU emulator (`emu_mcu.rs`). |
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

# Compile & JIT-execute a Rust file on GPU with -O2 MIR optimizer (verified byte-for-byte vs CPU)
.\gpurustc.exe run examples\fib.rs --fn fib --arg 20 --opt-level 2 --backend verify

# Compile embedded MCU firmware (RISC-V RV32IMAC / ARM Cortex-M Thumb-2) with -Os to linkable ELF32 .o (--gc-sections ready)
.\gpurustc.exe bench --funcs 100000 --target riscv32imac --opt-level s --gpus all --verify-exec
.\gpurustc.exe bench --funcs 100000 --target thumbv7em --opt-level s --gpus all --verify-exec
rustc --target riscv32imac-unknown-none-elf --crate-type lib --emit=mir -C opt-level=0 examples\mcu_firmware.rs -o mcu_rv32.mir
.\gpurustc.exe mir-compile mcu_rv32.mir -o mcu_rv32.o --emit riscv32imac --opt-level s --backend verify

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
