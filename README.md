# gpurustc

**Multi-ISA GPU-accelerated Rust compiler & `rustc` MIR codegen backend for NVIDIA CUDA and AMD HIP/ROCm.**

Targets **6 native GPU ISAs** — **`x86-64`** (Win64 COFF / SysV ELF64), **`AArch64`** (ARM64 / AAPCS64 ELF64, int + hardware `f64`/`f32` + `madd`/`msub`/`cbnz`/`ubfm`/`sbfm`/`cneg`), **Tensilica Xtensa LX7** (`xtensa-esp32s3-none-elf`, ESP32-S3 + hardware `f32` FPU), **RISC-V `RV32IMAC`** (ESP32-C3/C6), **ARM Cortex-M4/M7 `Thumb-2`** (`thumbv7em`), and **ARM Cortex-M0 `Thumb-1`** (`thumbv6m`, STM32F0) — verified 100% byte-for-byte against CPU oracles, formally verified in **Lean 4 (`47/47` targets, `0 sorryAx`)**, and running live on **3 real MCU boards**.

![gpurustc v1.6.0 — 6-ISA 1M-Function Throughput, AArch64/x86-64 Wins, MCU -Os Size & Live Silicon HIL Benchmarks](docs/benchmarks_amd_hip.png)

## Highlights

- **131–134 MLOC/s Multi-ISA Compilation & Faster-than-`rustc -O3` x86-64 Hot Loops:** Compiles **1M functions (9M LOC, 164 MB)** end-to-end in VRAM on `2× RTX 3090` in **`68.5 ms`** (`131.4 MLOC/s`, `2,392 MB/s`, W16 peak **`67.0 ms` / `134.3 MLOC/s`**, `−40%` output `80 → 48 MB`; `Thumb-1` **`107.3`**, `Thumb-2` **`107.2`**, `RV32IMAC` **`105.6 MLOC/s`**). Universal x86-64 passes (global-const `Rotr32`, redundant `u32` mask elision + imm32 narrowing, `0xFFFF_FFFF → mov r32`, `movzx` zero-ext, `add -128`, `test r, r`, forward/backward `rel8` jumps, 14-reg leaf allocation, loop-safe vreg reuse, branchless `abs`, flag-reuse `sub+jne`) make **`sha256_mix` (`bench_hash`) `1.55×` faster than `rustc -O3`** (`2.179 vs 3.371 µs`, `1,271 B`), **`sha256_compress_block` `1.42×` faster than `rustc -O3`** (`0.138 vs 0.196 µs`), and shrink `bench_win64_1000` `.obj` to **`94.0 KB` (`−42.9%` vs `rustc -O2` `164.7 KB`)**.
- **Smaller & Faster MCU Firmware — Zero-Spill `crc64` Beats `rustc -Os` on Thumb-1/2 & BOTH Boards:** Universal `-Os` passes (in-place state coalescing, overflow-proof forward `b<cc>.n`, ABI narrow-param flags, multi-use foldable const splitting, bitmask folding, large-leaf `r2/r3` Thumb-1/2 regalloc, `normalize_counted_loops`, `simplify_mcu_known_bits`, `sink_pure_def_past_last_read`, `bics`/`uxtb`/`uxth`, Thumb-1 literal pool, `Rotr32`, `MulHiU`, `Ret2`, `VFPv4-SP` `f32`) beat `rustc -Os` on **Thumb-1 `crc64` (`82 B < 96 B`, `−14.6%`, 0 spills!)**, **Thumb-2 `crc64` (`86 B < 90 B`, `−4.4%`, 0 spills!)**, and `mcu_fw` (`110 < 128 B` Thumb-1, `110 < 134 B` Thumb-2, `120 < 128 B` RV32), and **live on real silicon**: **STM32F051** beats `rustc -Os` on **`crc64_rs` (`1.16×`, `12,460 < 14,403 cyc`, `2.03×` vs W15!)**, **`chacha512` (`1.16×`)** & **`crc32_rs` (`1.08×`)**; **ESP32-C6** beats `rustc -Os` **4/4** (**`crc32_rs` `1.19×`**, **`crc64_rs` `1.09×`**, **`pipe2k` `1.01×`**, **`chacha4k` `1.01×`**).
- **6th Native GPU ISA — `AArch64` (ARM64 / AAPCS64) & Formal Lean 4 Verification:** `23rd` GPU kernel `k_mir_to_aarch64` compiles **1M functions (9M LOC)** in **`76.3 ms`** (**`118.0 MLOC/s`**, `48.0 MB` code — **`−14.3%`** via `madd`/`msub`, `cbz`/`cbnz`, `ubfm`/`sbfm` immediate shifts, global single-def const folding & branchless `cneg` `abs`) with full integer + hardware `f64`/`f32` FP, ELF64 (`EM_AARCH64`), and built-in 64-bit emulator (`--verify-exec` PASS). Core optimizer passes, 9-state DFA monoid, ABI layouts, all 6 ISA encoders, register-allocator soundness (`RegAllocProofs`), and stack-frame alignment (`StackFrameProofs`) are machine-checked in **Lean 4** (`47/47` Lake targets, `0 sorryAx`, `leanchecker` PASS).
- **Xtensa LX7 (`ESP32-S3`) Hardware `f32` FPU & Beats `rustc +esp -Os` on Size & Live Silicon:** Windowed ABI (`entry`/`call8`/`retw.n`), 16-bit Code Density (`.n`), self-contained `l32r` literal pools, `1 << k` inline shifts, `B4CONST`/`B4CONSTU` immediate branches, hardware `abs`, hardware `f32` FPU (`add.s`/`sub.s`/`mul.s`/`float.s`/`trunc.s`/`olt.s`/`rfr`/`wfr`), direct-`a2` tail returns, even-pair `u64` ABI alignment, `extui`, `ssai+src` `Rotr32`, and direct `beqz`/`bnez` zero-branch fusion (`k_mir_to_xtensa`, **`113.3 MLOC/s` @ `1M`** in `79.45 ms`). Real 13-kernel `.text` totals **`736 B < 750 B`** `rustc +esp -Os`, with **`crc8..crc64` 4/4 smaller than `-Os`** (`91 < 98 B`); live on **Waveshare ESP32-S3-Touch-LCD-2 (`COM7`, `109 KB`, `PASS 14/14` incl. bit-exact `f32` IMU FPU kernels)**: **`crc32rs4k` `1.12×`**, **`chacha4k` `1.11×`**, **`crc64rs2k` `1.11×`** faster than `rustc +esp -Os`.
- **Verified on Live Silicon (3 Boards!), Real-Rust MIR Coverage & Dual-Vendor Prebuilt Kernels:** Running live on **Waveshare ESP32-S3-Touch-LCD-2** (Xtensa LX7 + FPU, **`14/14 PASS`**, `109 KB`), **Waveshare ESP32-C6-LCD-1.47** (Wi-Fi 6 + RTOS + LCD, **`13/13 PASS`** incl. **`gpu_crc64_rs` `94 B`**, `491.9 KB`), and **STM32F051R8T6 Discovery Kit** (ARM Cortex-M0, **`2,266 B`** Flash, **`10/10 PASS`** incl. autonomous Thumb-1 **`gpu_crc64_rs` `82 B`**). MIR importer supports real `rustc --emit=mir` structs/tuples/`Option`/`Result` (`ok_or`/`or`/`and`/`ok`/`err`), `[T; N]` SROA arrays, `ptr::copy_nonoverlapping` (`memcpy`), `ptr::write_bytes` (`memset`), `<&[T] as PartialEq>` (`memcmp`), `slice::{starts_with, ends_with, get, first, last}`, `abs_diff`, `midpoint`, trap-free `checked_div`/`checked_rem`, `ilog2`, `isqrt`, `leading_ones`/`trailing_ones` (**106/106 tests PASS**). Ships prebuilt universal **`cuda/gpurustc_kernels.fatbin`** (`sm_75..sm_120`, `23/23` kernels) AND **`cuda/gpurustc_kernels.hsaco`** (AMD RDNA 2/3/4 `gfx1030..gfx1201`, `23/23` kernels/arch). Uncached `cargo build --lib` audit across **98 crates**: **`2,345` functions offloaded**.
- **Drop-In `cargo` Plugin & Native Nightly Backend:** Works with any Rust version (`stable`/`beta`/`nightly`) via `RUSTC_WRAPPER=gpurustc`, OR natively on `nightly` via standalone `-Z codegen-backend` (`crates/gpurustc-rustc-backend`, zero `--emit=mir` dump, **`3.14×–3.78×` faster** than `rustc -O2/-Os` at `N=5,000`, `100%` `GPU==CPU` verify PASS, warm `gpurustc daemon` IPC, Win64 `.obj` compaction, transparent LLVM fallback). Dynamically loads official NVIDIA (`nvcuda.dll`/`libcuda.so.1`) or AMD ROCm/HIP (`amdhip64*.dll`/`libamdhip64.so`) drivers.

---

## Benchmarks at a Glance

### 1. Multi-ISA 1M-Function Throughput & MCU `-Os` Code Size (`2× RTX 3090`)

| Target ISA | `1M` Funcs (9M LOC) | Throughput | Code Size / Runtime vs `rustc` | Live Silicon (HIL) |
| --- | ---: | ---: | ---: | --- |
| **`x86-64`** (Win64 / SysV) | **`68.51 ms`** | **`131.4 MLOC/s`** (W16 `134.3`) | **`sha256_blk` `1.42×`, `bench_hash` `1.55×` faster than `rustc -O3`**; `win64_1000` **`94 < 165 KB`** | Win64 & Linux x64 JIT (`100% GPU==CPU`) |
| **`AArch64`** (ARM64 / AAPCS64) | **`76.28 ms`** | **`118.0 MLOC/s`** (`715 MB/s`) | **`48.0 MB` (`−14.3%`)** via `madd`/`msub`/`cbnz`/`ubfm`/`sbfm`/`cneg`; hw `f64`/`f32` FP | Built-in 64-bit emulator (`100% GPU==CPU`, `--verify-exec` PASS) |
| **`ARMv6-M`** (`thumbv6m`) | **`83.91 ms`** | **`107.3 MLOC/s`** (`77×`) | **`crc64 82 B < 96 B` (−14.6%, 0 spills!)**; `mcu_fw 110 < 128 B` | **STM32F051R8T6** (`10/10 PASS`, **`2,266 B`**, **`crc64 1.16×`**, `chacha` **`1.16×`**, `crc32_rs` **`1.08×`**) |
| **`ARMv7E-M`** (`thumbv7em`) | **`83.94 ms`** | **`107.2 MLOC/s`** (`77×`) | **`crc64 86 B < 90 B` (−4.4%, 0 spills!)**; `mcu_fw 110 < 134 B` | `VFPv4-SP` `f32` + `u64` pairs `GPU==CPU` PASS; `stm32f4xx-hal` `864` funcs |
| **`Xtensa LX7`** (`xtensa-esp32s3`) | **`79.45 ms`** | **`113.3 MLOC/s`** (`82×`) | **13-kernel `736 < 750 B`**; `crc8..crc64` 4/4 < `-Os` (`91<98 B`); hw `f32` FPU | **ESP32-S3-Touch-LCD-2** (`14/14 PASS`, **`109 KB`**, **`crc32 1.12×`**, **`chacha 1.11×`**, **`crc64 1.11×`**) |
| **`RV32IMAC`** (`riscv32imac`) | **`85.27 ms`** | **`105.6 MLOC/s`** (`76×`) | `crc64` **`94 B`** (vs `90 B`), `crc16` **`64 B`**, `mcu_fw 120 < 128 B` | **ESP32-C6-LCD-1.47** (`13/13 PASS`, **`crc32_rs 1.19×`**, **`crc64_rs 1.09×`**, **`pipe2k/chacha 1.01×`**) |

### 2. Multi-GPU & Real-Repository Benchmarks (NVIDIA + AMD)

| GPU (Arch) | `20K` Cold (vs `rustc -O3`) | `500K` (4.5M LOC) | `Mega 9×` Real Corpus (3.36M LOC, 109 MB) |
| --- | ---: | ---: | ---: |
| **2× NVIDIA RTX 3090** (`sm_86`, Win) | **`4.33 ms`** (**`854.8×`**) | **`45.55 ms`** (**`98.8M LOC/s`**) | **`19.57 ms`** (**`170.6M LOC/s`**, **`55.0×`** vs 7950X) |
| **NVIDIA RTX 5090** (`sm_120`, WSL2) | **`4.95 ms`** (**`949.8×`**) | **`90.11 ms`** (`49.9M LOC/s`, `66×`) | **`23.27 ms`** (**`144.2M LOC/s`**, **`65.7×`**) |
| **AMD RX 9070 XT** (`gfx1201`, WSL2) | **`19.83 ms`** (`113.6×`) | **`93.36 ms`** (`48.2M LOC/s`, `33.5×`) | **`79.27 ms`** (`42.3M LOC/s`, `10.8×`) |
| **AMD RX 7800 XT** (`gfx1101`, WSL2) | **`16.18 ms`** (`148.6×`) | **`95.54 ms`** (`47.1M LOC/s`, `32.2×`) | **`76.76 ms`** (`43.7M LOC/s`, `11.8×`) |

> **Full benchmark tables** (stock `rustc` hybrid pipeline, warm daemon `1.41×` / `8.1×` cache hits, `ruff`/`bevy`/`rust-analyzer`/`nushell`/`tokio`/`ripgrep` audits, and per-wave history): **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** · **[docs/AMD_HIP.md](docs/AMD_HIP.md)** · **[docs/RUSTC_INTEGRATION.md](docs/RUSTC_INTEGRATION.md)**.

---

## Live Hardware Demos

- **[`examples/esp32s3_touch_imu_demo`](examples/esp32s3_touch_imu_demo/src/main.rs)** — Standalone **Waveshare ESP32-S3-Touch-LCD-2** (Tensilica Xtensa LX7, ST7789T3 240×320 + QMI8658 IMU `0x6B` on `GPIO48/47` + CST816D `GPIO46` wake-poll) demo linking 13 GPU-compiled Xtensa LX7 kernels (**`109,216 B` / `0.67%`**, **`13/13 PASS`**, total 13-kernel `.text` **`736 < 750 B`**, on-chip **`crc32rs4k 1.12×`**, **`chacha4k 1.11×`**, **`crc64rs2k 1.11×`** faster than `rustc +esp -Os`; `pipe2k` `4,497` vs `3,999 µs` inlined).
- **[`examples/esp32c6_wifi_imu_demo`](examples/esp32c6_wifi_imu_demo/src/main.rs)** — Full Wi-Fi 6 + `esp-rtos` + ST7789 172×320 LCD firmware on **Waveshare ESP32-C6-LCD-1.47** linking 13 GPU-compiled `RV32IMAC` kernels (`491,920 B`, **`13/13 PASS`** incl. **`gpu_crc64_rs` `94 B`**, beats `rustc -Os` 4/4 on-chip: `crc32_rs` **`1.19×`**, `crc64_rs` **`1.09×`**, `pipe2k` **`1.01×`**, `chacha4k` **`1.01×`**).
- **[`examples/esp32c6_lcd_demo`](examples/esp32c6_lcd_demo/src/main.rs)** — Slim `31 KB` bare-metal ST7789 LCD plasma demo (`5/5 PASS`, `~16 FPS`).
- **[`examples/stm32f051_discovery_demo`](examples/stm32f051_discovery_demo/src/main.rs)** — Bare-metal **`2,266 B`** **STM32F051R8T6 Discovery Kit** (ARM Cortex-M0) demo linking 10 GPU-compiled pure 16-bit `Thumb-1` kernels (**`10/10 PASS`** incl. zero-spill **`gpu_crc64_rs` `82 B` < `96 B` @ `12,460 < 14,403 cyc` (`1.16×` faster!)**, `chacha512` **`1.16×`**, `crc32_rs` **`1.08×`**, `gpio 12==12 B`, `crc8 50==50 B`, live `PC9`/`PC8` LEDs via `gpu_gpio_set_mask`).

---

## Quick Start

### 1. Run Prebuilt CLI (Windows x64 & Linux x64)

Download from [Releases](https://github.com/danusha2345/gpurustc/releases) (includes `gpurustc` + universal `sm_75..sm_120` fatbin + AMD HIP build scripts):

```powershell
# Self-diagnostic across all detected NVIDIA/AMD GPUs
.\gpurustc.exe doctor

# Benchmark vs installed rustc -O0 / -O3
.\gpurustc.exe bench --funcs 20000 --compare-rustc

# Multi-GPU scale benchmark (x86-64 / aarch64 / xtensa-esp32s3 / riscv32imac / thumbv7em / thumbv6m)
.\gpurustc.exe bench --funcs 100000 --target aarch64 --gpus all

# Compile real rustc --emit=mir to linkable ELF32 .o (or Win64 .obj / SysV .o)
rustc --target thumbv6m-none-eabi --crate-type lib --emit=mir examples\mcu_firmware.rs -o mcu.mir
.\gpurustc.exe mir-compile mcu.mir -o mcu.o --target thumbv6m --opt-level s --backend verify

# Scan & lex any real Rust repository on GPU
.\gpurustc.exe corpus path\to\rust-repo --backend gpu --gpus all
```

### 2. Use with `cargo` (Any Rust Version)

```powershell
# Windows (PowerShell) — optional warm GPU daemon keeps contexts & RAM LRU cache hot
.\gpurustc.exe daemon start --background --gpus all
$env:RUSTC_WRAPPER = "C:\path\to\gpurustc.exe"
$env:GPURUSTC_MIR_OFFLOAD = "1"
$env:GPURUSTC_DAEMON = "auto"        # auto | 1 | 0
$env:GPURUSTC_GPU_BACKEND = "auto"   # auto | cuda | hip
cargo build
```

```bash
# Linux (NVIDIA CUDA or AMD ROCm/HIP)
export RUSTC_WRAPPER="/path/to/gpurustc"
export GPURUSTC_MIR_OFFLOAD=1
cargo build
```

### 3. Build from Source

```powershell
# Optional: rebuild NVIDIA fatbin (--threads 0) or AMD HIP .hsaco
.\cuda\build_kernels.ps1           # NVIDIA CUDA (sm_75..sm_120 + PTX)
./scripts/build_hip_kernels.sh --native  # Linux AMD ROCm/HIP

cargo test --workspace
cargo build --release --workspace
```

---

## Architecture

```text
Rust Source (.rs) ──► [1. 64-bit DFA Monoid Lexer (CUDA / HIP)]
                           ▼
                      [2. GPU VRAM Parser / rustc --emit=mir Importer + -O2/-Os Opt]
                           ▼
                      [3. Parallel Multi-ISA Codegen (1 GPU thread / fn, 23 kernels)]
                          x86-64 · AArch64 · Xtensa LX7 · RISC-V RV32IMAC · ARM Thumb-2 · ARM Thumb-1
                           ▼
                      COFF (.obj) · ELF64 (.o) · ELF32 (.o, --gc-sections) · JIT · MCU Emu
```

| Crate | Role |
| --- | --- |
| `gpurustc-ir` | Flat `#[repr(C)]` VRAM-ready IR (`Token`, `MirModule`, `TargetAbi`, `CodegenResult`). |
| `gpurustc-lexer` | 9-state parallel DFA monoid Rust lexer & CPU oracle. |
| `gpurustc-frontend` | Multi-threaded Rust subset parser & GPU fn-span slice parser. |
| `gpurustc-codegen` | `-O0/-O1/-O2/-Os` MIR optimizer, x86-64 / Xtensa LX7 / RV32IMAC / Thumb-2 / Thumb-1 emitters, COFF/ELF64/ELF32 writers, JIT & strict MCU emulator. |
| `gpurustc-cuda` | Zero-dependency dynamic CUDA & AMD HIP/ROCm loader, async streams & multi-GPU pool. |
| `gpurustc-cli` | CLI (`doctor`, `run`, `compile`, `mir-compile`, `corpus`, `bench`, `daemon`) & `RUSTC_WRAPPER`. |
| `gpurustc-rustc-backend` | Optional standalone `nightly` `-Z codegen-backend` plugin (direct in-memory MIR, warm daemon IPC, LLVM fallback). |

---

## Mirrors

- **GitHub:** https://github.com/danusha2345/gpurustc
- **GitLab:** https://gitlab.com/pipecpriam/gpurustc
- **Forgejo:** https://git.danik2files.ru/danik/gpurustc
