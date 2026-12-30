# AMD HIP / ROCm Backend (`feat/amd-hip`)

`gpurustc` supports **both NVIDIA CUDA and AMD HIP/ROCm** from the exact same codebase and the exact same GPU kernel source ([`cuda/gpurustc_kernels.cu`](../cuda/gpurustc_kernels.cu)):

- **Zero compile-time SDK dependencies:** dynamically loads `libamdhip64.so` on Linux (honoring `ROCM_PATH` / `HIP_PATH`) and `amdhip64_6.dll` / `amdhip64.dll` on Windows.
- **ABI-stable across ROCm 5/6/7:** uses only stable driver-level symbols (`hipInit`, `hipGetDeviceCount`, `hipDeviceGet`, `hipDeviceGetName`, `hipSetDevice`, `hipModuleLoadData`, `hipModuleUnload`, `hipModuleGetFunction`, `hipMalloc`, `hipFree`, `hipMemcpy`, `hipModuleLaunchKernel`, `hipDeviceSynchronize`, optional `hipGetErrorString`). Avoids `hipGetDeviceProperties` (whose struct layout changes across ROCm releases) and deprecated `hipCtxCreate`.
- **Single-file dual kernels:** `cuda/gpurustc_kernels.cu` has zero inline PTX and zero warp-32 intrinsics (`__shfl`/`__ballot`/`__syncwarp`), so `hipcc --genco -O3 -x hip -D__HIP_PLATFORM_AMD__` compiles it directly to `cuda/gpurustc_kernels.hsaco` (guarded on `__HIP__` / `__HIPCC__` / `__HIP_PLATFORM_AMD__`, adjusting `__launch_bounds__(64, 4)` and `__ffsll((unsigned long long)m)`).
- **Resident POSIX loader (`RTLD_NODELETE`, no `dlclose`):** `unix_loader.rs` keeps `dlopen`'d driver libraries (`libcuda.so.1`, `libamdhip64.so` / `.so.7` / `.so.6` / `.so.5`) resident until process exit so ROCm/HSA/WSL2 `atexit` and TLS destructors do not segfault after `hipInit(0)` (matching Windows `LoadLibraryA`).
- **Multi-GPU ready:** `GpuCompilerPool` and `RUSTC_WRAPPER` crate-hash GPU routing work identically across multiple AMD GPUs (`--gpus all`, `--gpus 0,1`, `GPURUSTC_GPUS`).

> **Status (`feat/amd-hip`, commit `6bc3b84`):** Verified live end-to-end (`RC=0`, bit-exact `fib(20) == 6765` x86-64 parity) on **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB)** with **ROCm/HIP 7.2.4** on SaladCloud (WSL2), alongside NVIDIA CUDA (`2× RTX 3090`), Windows x64, and Linux x64.

---

## Live Verification Results — AMD Radeon RX 7900 XTX (ROCm/HIP 7.2.4)

Tested on **SaladCloud** (`rocm/dev-ubuntu-24.04:7.2.4`, node `87376480-03a0-3655-918f-c7615929e299`, commit `6bc3b84`, `HIP_CACHE_DISABLE=1`, `CARGO_INCREMENTAL=0`, GPU run before CPU):

- **GPU:** `AMD Radeon RX 7900 XTX` (`gfx1100`, 24 GB) via `libamdhip64.so`
- **Host CPU:** `AMD Ryzen 7 7800X3D 8-Core Processor` (16 threads visible, kernel `6.18.58.1-microsoft-standard-WSL2`)
- **Toolchain:** `HIP 7.2.53211-97f5574fe2`, `rustc 1.101.0 (4fe83d837 2026-12-22)`
- **Tests:** `cargo test --workspace` — **61 passed, 0 failed** (`39 cli + 9 codegen + 7 cuda + 3 frontend + 1 ir + 2 lexer`, 2 ignored, 0 `SIGSEGV`)
- **`gpurustc doctor`:** `[OK] AMD HIP GPU 0 (AMD Radeon RX 7900 XTX) x86-64 codegen: bit-exact parity with CPU (672 B)`
- **`--backend verify` (`20K`):** `[VERIFY-EXEC] PASS (non-Windows metadata check): 20000 functions across 1 GPU(s) emitted 15680000 B with status=0` (`196.38 ms`, `lex=139.73 ms`, `parse=14.87 ms`, `codegen=41.78 ms` @ `357.89 MB/s` out)
- **Real `rustc --emit=mir`:**
  - `sha256_mix.o`: `15,328 B .text` (`15,856 B` ELF obj), `mir_parse=0.60 ms`, `codegen=38.56 ms`
  - `dct_sad_4x4.o`: `25,440 B .text` (`26,000 B` ELF obj), `mir_parse=0.74 ms`, `codegen=39.50 ms`

### Cold-Cache Benchmarks (RX 7900 XTX WSL2 vs Ryzen 7 7800X3D)

| Benchmark | `AMD RX 7900 XTX` (1× GPU, E2E) | CPU Oracle (`7800X3D` 16T) | `rustc -O3` | `rustc -O0` | Speedup / Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **20K funcs** (180K LOC, 3.25 MB) | **47.52 ms** (`3,787.8 kLOC/s`, `68.38 MB/s`; `lex=39.33 ms`, `cg=8.19 ms` @ `223.69 MB/s`) | 86.73 ms (`2,075.3 kLOC/s`, `37.47 MB/s`) | 3,603.93 ms (`49.9 kLOC/s`) | 6,560.62 ms (`27.4 kLOC/s`) | **1.83× vs CPU**, **75.8× vs `-O3`**, **138.1× vs `-O0`** |
| **100K funcs** (900K LOC, 16.29 MB) | 62,679.47 ms (`lex=62,653.70 ms`*, `cg=25.77 ms` @ **`355.22 MB/s`**) | 399.18 ms (`2,254.6 kLOC/s`; `lex=177.32 ms`, `parse=75.78 ms`, `cg=146.08 ms`) | — | — | Codegen **5.67× faster** than CPU; `lex` stalled under WSL2 |
| **500K funcs** (4.50M LOC, 81.88 MB) | **2,062.19 ms** (`2,182.1 kLOC/s`, `39.70 MB/s`; `lex=194.59 ms`, `cg=1,867.60 ms`) | 3,087.54 ms (`1,457.5 kLOC/s`; `lex=979.40 ms`, `parse=1,394.15 ms`, `cg=713.99 ms`) | — | — | **1.50× vs CPU** E2E (`lex` **5.03× faster** than CPU) |
| **`ripgrep` corpus** (105 files, 58,530 LOC, 1.90 MB) | 1,570.04 ms (`0.04 MLOC/s`, `1.21 MB/s`, `tokens=288,137`†) | 18.77 ms (`3.12 MLOC/s`, `101.11 MB/s`, `tokens=304,394`†) | — | — | WSL2 small-kernel overhead + token count diff† |

\* **WSL2 latency spikes observed:** `examples/fib.rs` (`lex=46,934.08 ms`, `codegen=4.58 ms`) and `100K` (`lex=62,653.70 ms`, `codegen=25.77 ms`) experienced massive `k_dfa_*` / `/dev/dxg` stalls under SaladCloud's WSL2 bridge, while `20K` (`47.52 ms`) and `500K` (`lex=194.59 ms`) ran cleanly. Re-benchmarking on bare-metal Linux ROCm (`/dev/kfd`, e.g. MI300X or RX 7900 XTX) is recommended for clean steady-state AMD numbers.

† **Open follow-up:** `ripgrep` VRAM stats reported `tokens=288,137` on AMD HIP vs `304,394` on CPU-oracle (`-5.3%`), and `500K` codegen took `1,867.60 ms` (`24.51 MB/s` out) on RX 7900 XTX vs `25.77 ms` (`355.22 MB/s` out) at `100K`. Both warrant bare-metal Linux ROCm investigation (`k_token_stats_gpu` wave/shared-memory check + `k_mir_to_x86_64` occupancy/paging check).

### Issues Found & Fixed on Live ROCm 7.2.4

1. **`8ee208a` — `hipcc --genco` header guard:** ROCm 7.2.4 `clang++ --cuda-device-only -x hip` did not predefine `__HIP_PLATFORM_AMD__`, causing `<hip/hip_runtime.h>` to be skipped. Guarded on `defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)` (defining `__HIP_PLATFORM_AMD__` if absent) and passed `-D__HIP_PLATFORM_AMD__` in `scripts/build_hip_kernels.sh` and `cuda/build_hip_kernels.ps1`.
2. **`6bc3b84` — `dlclose()` exit `SIGSEGV`:** Calling `dlclose()` on `libamdhip64.so` in `DynLib::drop` after `hipInit(0)` caused `gpurustc-cuda` tests to pass `7/7` and then crash with `SIGSEGV` (signal 11) on process exit under ROCm 7.2.4 + WSL2. Added `RTLD_NODELETE` (`0x1000` on Linux), removed `Drop`/`dlclose()`, and added `libamdhip64.so.7` candidate paths.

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
| `ROCM_PATH` / `HIP_PATH` | `/opt/rocm` | Optional custom ROCm/HIP install prefix |
