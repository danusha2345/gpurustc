# Build the 5 scalar RV32IMAC kernels on GPU (or CPU fallback) into gpu_kernels.o
# Usage: .\build_gpu_kernels.ps1 [-Backend verify|gpu|cpu]
param(
    [string]$Backend = "auto"
)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent (Split-Path -Parent $here)
$mir = Join-Path $here "gpu_kernels.mir"
$obj = Join-Path $here "gpu_kernels.o"
rustc --edition=2024 --target riscv32imac-unknown-none-elf --crate-type lib --emit=mir -C opt-level=0 (Join-Path $here "kernels\src\lib.rs") -o $mir
& (Join-Path $root "target\release\gpurustc.exe") mir-compile $mir -o $obj --emit riscv32imac --opt-level s --backend $Backend
Remove-Item $mir -Force -ErrorAction SilentlyContinue
Write-Host "OK: $obj"
