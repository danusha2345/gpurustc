# AMD HIP / ROCm Backend (`feat/amd-hip`)

`gpurustc` supports **both NVIDIA CUDA and AMD HIP/ROCm** from the exact same codebase and the exact same GPU kernel source ([`cuda/gpurustc_kernels.cu`](../cuda/gpurustc_kernels.cu)):

- **Zero compile-time SDK dependencies:** dynamically loads `libamdhip64.so` on Linux (honoring `ROCM_PATH` / `HIP_PATH`) and `amdhip64_6.dll` / `amdhip64.dll` on Windows.
- **ABI-stable across ROCm 5/6/7:** uses only stable driver-level symbols (`hipInit`, `hipGetDeviceCount`, `hipDeviceGet`, `hipDeviceGetName`, `hipSetDevice`, `hipModuleLoadData`, `hipModuleUnload`, `hipModuleGetFunction`, `hipMalloc`, `hipFree`, `hipMemcpy`, `hipModuleLaunchKernel`, `hipDeviceSynchronize`, optional `hipGetErrorString`). Avoids `hipGetDeviceProperties` (whose struct layout changes across ROCm releases) and deprecated `hipCtxCreate`.
- **Single-file dual kernels:** `cuda/gpurustc_kernels.cu` has zero inline PTX and zero warp-32 intrinsics (`__shfl`/`__ballot`/`__syncwarp`), so `hipcc --genco -O3 -x hip` compiles it directly to `cuda/gpurustc_kernels.hsaco` (with `#ifdef __HIP_PLATFORM_AMD__` adjusting `__launch_bounds__(64, 4)` and `__ffsll((unsigned long long)m)`).
- **Multi-GPU ready:** `GpuCompilerPool` and `RUSTC_WRAPPER` crate-hash GPU routing work identically across multiple AMD GPUs (`--gpus all`, `--gpus 0,1`, `GPURUSTC_GPUS`).

> **Note:** On this branch (`feat/amd-hip`), NVIDIA CUDA (`2× RTX 3090`), Windows x64, and Linux x64 builds are verified; **live execution on AMD ROCm hardware is pending a Vast.ai AMD GPU test run**.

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
