# gpurustc — GPU-Accelerated Rust Compiler on CUDA

An experimental GPU-accelerated Rust compiler and CUDA x86-64 codegen backend designed to offload parallelizable Rust compilation phases onto NVIDIA CUDA cores (compatible with both Native NVIDIA drivers and [GCL6](https://github.com/danusha2345/gpu-compute-lab)).

## Architecture

```
Rust Source (.rs)
   │
   ▼  [Phase 1: GPU Parallel DFA Monoid Lexer — O(log N) prefix scan]
Flat Token Stream + Structural Brace-Depth Index (VRAM)
   │
   ▼  [Phase 2: Flat-Array Frontend / rustc MIR Ingestion]
Flat MIR (MirFunc[], MirInst[] — zero heap pointers)
   │
   ▼  [Phase 3: GPU Massively Parallel x86-64 Codegen — 1 thread/warp per fn]
x86-64 Machine Code (Windows x64 / System V ABI) + COFF/ELF64 .obj
```

## Workspace Crates
- `gpurustc-ir`: `#[repr(C)]` flat VRAM-ready IR (`Token`, `MirModule`, `MirFunc`, `MirInst`, `CodegenResult`).
- `gpurustc-lexer`: 9-state DFA monoid parallel lexer + structural brace-depth scanner (CPU oracle + CUDA parity).
- `gpurustc-frontend`: Fast Rust subset parser lowering directly to flat `MirModule`.
- `gpurustc-codegen`: Linear-scan x86-64 machine-code emitter (Win64 & SysV ABI), COFF/ELF64 `.obj` writer, and in-memory JIT runner.
- `gpurustc-cuda`: Zero-dependency dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) runner for `cuda/gpurustc_kernels.cu`.
- `gpurustc-cli`: CLI (`compile`, `run`, `bench`) with `--backend auto|gpu|cpu|verify`.

## Quick Start

```powershell
# Compile CUDA kernels (universal sm_75+ PTX)
.\cuda\build_kernels.ps1

# Build & run all tests
cargo test --workspace

# JIT-compile and run a Rust file to native x86-64
cargo run --release -- run examples\fib.rs --fn fib --arg 20

# Benchmark 10,000 Rust functions (~500K LOC)
cargo run --release -- bench --funcs 10000 --backend auto
```
