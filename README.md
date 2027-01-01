# gpurustc

**Multi-ISA GPU-accelerated Rust compiler & `rustc` MIR codegen backend for NVIDIA CUDA and AMD HIP/ROCm.**

Targets **`x86-64`** (Win64 COFF / SysV ELF64), **RISC-V `RV32IMAC`** (ESP32-C3/C6), **ARM Cortex-M4/M7 `Thumb-2`** (`thumbv7em`), and **ARM Cortex-M0 `Thumb-1`** (`thumbv6m`, STM32F0) — verified 100% byte-for-byte against the CPU oracle and live on real hardware.

![gpurustc — Multi-ISA 1M-Function Throughput, MCU -Os Size & Live Silicon HIL Benchmarks](docs/benchmarks_amd_hip.png)

## Highlights

- **100+ MLOC/s Multi-ISA Compilation:** Compiles **1M functions (9M LOC, 164 MB)** end-to-end in VRAM on `2× RTX 3090` in **`76–83 ms`** (**`117.4 MLOC/s`** `x86-64`, **`109.7 MLOC/s`** `Thumb-1`, **`108.5 MLOC/s`** `Thumb-2`, **`107.9 MLOC/s`** `RV32IMAC` — **`78×`–`84×` faster than CPU**).
- **Smaller & Faster MCU Firmware than `rustc -Os` on ALL 3 MCU ISAs:** Universal `-Os` passes (`bics`, `uxtb`/`uxth`, `mvns`, Thumb-1 PC-relative literal pool, `Rotr32`, `nz_reg` `cmp #0` elision, RVC/Thumb-1, per-fn `.text.<fn>` for `rust-lld --gc-sections`) beat `rustc -Os` **5/5 on code size** (**`110 < 128 B`** Thumb-1, **`110 < 134 B`** Thumb-2, **`120 < 128 B`** RV32, **`154 < 172 B`** STM32F051, **`476 < 494 B`** ESP32-C6) and **4/4 on live silicon speed** (**STM32F051** `chacha512` `21.5k < 26.1k cyc`, `crc256` `25,573 < 25,576 cyc`; **ESP32-C6** `3×JAL` `3,955 < 4,054 µs`, `ChaCha` `6,818 < 6,855 µs`).
- **Verified on Live Silicon & Third-Party Crates:** Running live on **Waveshare ESP32-C6-LCD-1.47** (Wi-Fi 6 + RTOS + LCD, `9/9 PASS`, 3,200+ AP scans) and **STM32F051R8T6 Discovery Kit** (ARM Cortex-M0, **`1,120 B`** Flash, `6/6 PASS`). Audited via `RUSTC_WRAPPER` on **`stm32f0xx-hal`** (`987` funcs, GC `−99.83%`), **`embedded-graphics`** (`307` funcs, GC `−99.90%`), **`stm32f4xx-hal`**, **`heapless`**, and **`crc-rs`**.
- **Drop-In `cargo` Plugin & Zero Runtime SDK:** Works with any Rust version (`stable`/`beta`/`nightly`) via `RUSTC_WRAPPER=gpurustc` + warm GPU daemon (`gpurustc daemon start`), dynamically loading official NVIDIA (`nvcuda.dll`/`libcuda.so.1`, `sm_75..sm_120`) or AMD ROCm/HIP (`amdhip64*.dll`/`libamdhip64.so`) drivers.

---

## Benchmarks at a Glance

### 1. Multi-ISA 1M-Function Throughput & MCU `-Os` Code Size (`2× RTX 3090`)

| Target ISA | `1M` Funcs (9M LOC) | Throughput | `mcu_firmware` `-Os` vs `rustc -Os` | Live Silicon (HIL) |
| --- | ---: | ---: | ---: | --- |
| **`x86-64`** (Win64 / SysV) | **`76.68 ms`** | **`117.4 MLOC/s`** (`84×`) | `-O2` kernels **`1.51×`–`3.50×`** faster than `rustc -O0` | Win64 & Linux x64 JIT (`8/8 PASS`) |
| **`ARMv6-M`** (`thumbv6m`) | **`82.06 ms`** | **`109.7 MLOC/s`** (`79×`) | **`110 B` < `128 B`** (`−18 B` raw) | **STM32F051R8T6** (`6/6 PASS`, **`1,120 B`**, **`1.21×`** faster) |
| **`ARMv7E-M`** (`thumbv7em`) | **`82.98 ms`** | **`108.5 MLOC/s`** (`78×`) | **`110 B` < `134 B`** (`−24 B` raw) | `stm32f4xx-hal` `num_conv` `−37.5%` |
| **`RV32IMAC`** (`riscv32imac`) | **`83.44 ms`** | **`107.9 MLOC/s`** (`78×`) | **`120 B` < `128 B`** (`−8 B` raw) | **ESP32-C6-LCD-1.47** (`9/9 PASS`, **`1.03×`** faster) |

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

- **[`examples/esp32c6_wifi_imu_demo`](examples/esp32c6_wifi_imu_demo/src/main.rs)** — Full Wi-Fi 6 + `esp-rtos` + ST7789 172×320 LCD firmware on **Waveshare ESP32-C6-LCD-1.47** linking 9 GPU-compiled `RV32IMAC` kernels (`476 B` raw `< rustc -Os 494 B`, `9/9 PASS`, beats `rustc -Os` on-chip).
- **[`examples/esp32c6_lcd_demo`](examples/esp32c6_lcd_demo/src/main.rs)** — Slim `31 KB` bare-metal ST7789 LCD plasma demo (`5/5 PASS`, `~16 FPS`).
- **[`examples/stm32f051_discovery_demo`](examples/stm32f051_discovery_demo/src/main.rs)** — Bare-metal **`1,120 B`** **STM32F051R8T6 Discovery Kit** (ARM Cortex-M0) demo linking 6 GPU-compiled pure 16-bit `Thumb-1` kernels (**`154 B < 172 B` `rustc -Os`**, `6/6 PASS`, `chacha512` **`1.21×` faster** & `crc256` faster on-chip, live `PC9`/`PC8` LEDs via `gpu_gpio_set_mask`).

---

## Quick Start

### 1. Run Prebuilt CLI (Windows x64 & Linux x64)

Download from [Releases](https://github.com/danusha2345/gpurustc/releases) (includes `gpurustc` + universal `sm_75..sm_120` fatbin + AMD HIP build scripts):

```powershell
# Self-diagnostic across all detected NVIDIA/AMD GPUs
.\gpurustc.exe doctor

# Benchmark vs installed rustc -O0 / -O3
.\gpurustc.exe bench --funcs 20000 --compare-rustc

# Multi-GPU scale benchmark (x86-64 / riscv32imac / thumbv7em / thumbv6m)
.\gpurustc.exe bench --funcs 100000 --target thumbv6m --opt-level s --gpus all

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
                      [3. Parallel Multi-ISA Codegen (1 GPU thread / fn)]
                          x86-64 · RISC-V RV32IMAC · ARM Thumb-2 · ARM Thumb-1
                           ▼
                      COFF (.obj) · ELF64 (.o) · ELF32 (.o, --gc-sections) · JIT · MCU Emu
```

| Crate | Role |
| --- | --- |
| `gpurustc-ir` | Flat `#[repr(C)]` VRAM-ready IR (`Token`, `MirModule`, `TargetAbi`, `CodegenResult`). |
| `gpurustc-lexer` | 9-state parallel DFA monoid Rust lexer & CPU oracle. |
| `gpurustc-frontend` | Multi-threaded Rust subset parser & GPU fn-span slice parser. |
| `gpurustc-codegen` | `-O0/-O1/-O2/-Os` MIR optimizer, x86-64 / RV32IMAC / Thumb-2 / Thumb-1 emitters, COFF/ELF64/ELF32 writers, JIT & strict MCU emulator. |
| `gpurustc-cuda` | Zero-dependency dynamic CUDA & AMD HIP/ROCm loader, async streams & multi-GPU pool. |
| `gpurustc-cli` | CLI (`doctor`, `run`, `compile`, `mir-compile`, `corpus`, `bench`, `daemon`) & `RUSTC_WRAPPER`. |

---

## Mirrors

- **GitHub:** https://github.com/danusha2345/gpurustc
- **GitLab:** https://gitlab.com/pipecpriam/gpurustc
- **Forgejo:** https://git.danik2files.ru/danik/gpurustc
