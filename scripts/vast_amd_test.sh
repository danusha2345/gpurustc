#!/usr/bin/env bash
# Turnkey Vast.ai / cloud AMD ROCm verification & cold-cache benchmark script for gpurustc.
#
# Usage:
#   ./scripts/vast_amd_test.sh [--all-archs] [--corpus /path/to/rust-repo]
#
# Steps:
#   1. Print ROCm, GPU, and CPU info
#   2. Ensure rustc/cargo are installed (auto-installs rustup stable if missing)
#   3. Build cuda/gpurustc_kernels.hsaco via scripts/build_hip_kernels.sh
#   4. Run cargo test --workspace && cargo build --release --workspace
#   5. Run gpurustc doctor (verifies fib(20) == 6765 bit-exact on EVERY AMD GPU)
#   6. Run --backend verify checks (examples/fib.rs, 20K bench, real rustc --emit=mir)
#   7. Run cold-cache benchmarks (HIP_CACHE_DISABLE=1, GPU before CPU, fresh process)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BUILD_MODE="--native"
CORPUS_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --all-archs) BUILD_MODE="--all"; shift ;;
        --corpus)
            if [[ $# -lt 2 ]]; then echo "ERROR: --corpus requires a directory" >&2; exit 1; fi
            CORPUS_DIR="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0 ;;
        *)
            echo "ERROR: unknown argument '$1'" >&2
            exit 1 ;;
    esac
done

echo "=== [1/7] System & ROCm Hardware Info ==="
lscpu | grep -E 'Model name|CPU\(s\):|Thread|Core' || true
if command -v rocm-smi >/dev/null 2>&1; then rocm-smi --showproductname --showvbios 2>/dev/null || rocm-smi || true; fi
if command -v rocm_agent_enumerator >/dev/null 2>&1; then
    echo "rocm_agent_enumerator:"
    rocm_agent_enumerator -t GPU || true
fi
if [[ -d /opt/rocm ]]; then
    export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
    export PATH="$ROCM_PATH/bin:$PATH"
    export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
fi
hipcc --version | head -n 3 || { echo "ERROR: hipcc not found — pick a ROCm image on Vast.ai (e.g. rocm/dev-ubuntu-24.04 or pytorch-rocm)." >&2; exit 1; }

echo "=== [2/7] Rust Toolchain ==="
if ! command -v cargo >/dev/null 2>&1; then
    echo "Installing rustup stable (minimal profile)..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    # shellcheck source=/dev/null
    source "$HOME/.cargo/env"
fi
rustc --version
cargo --version

echo "=== [3/7] Build AMD HIP Kernel Object (.hsaco) ==="
chmod +x scripts/build_hip_kernels.sh
./scripts/build_hip_kernels.sh "$BUILD_MODE"

echo "=== [4/7] Test & Release Build ==="
cargo test --workspace
cargo build --release --workspace
BIN="$ROOT_DIR/target/release/gpurustc"

echo "=== [5/7] gpurustc doctor ==="
"$BIN" doctor

echo "=== [6/7] Bit-Exact Verification (--backend verify) ==="
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

"$BIN" compile examples/fib.rs -o "$TMP_DIR/fib.o" --emit elf --backend verify --gpu-backend hip --gpus all
"$BIN" bench --funcs 20000 --backend verify --gpu-backend hip --gpus all

for bench_rs in benchmarks/sha256_mix.rs benchmarks/dct_sad_4x4.rs; do
    if [[ -f "$bench_rs" ]]; then
        base="$(basename "$bench_rs" .rs)"
        rustc --crate-type lib --emit=mir -O "$bench_rs" -o "$TMP_DIR/${base}.mir"
        "$BIN" mir-compile "$TMP_DIR/${base}.mir" -o "$TMP_DIR/${base}.o" --emit elf --backend hip --gpus all
    fi
done

echo "=== [7/7] Cold-Cache Benchmarks (AMD HIP vs CPU) ==="
export HIP_CACHE_DISABLE=1
export CARGO_INCREMENTAL=0
rm -rf "$HOME/.cache/amd_comgr" "$HOME/.cache/mesa_shader_cache" 2>/dev/null || true

GPU_COUNT="$(rocm_agent_enumerator -t GPU 2>/dev/null | grep -E '^gfx[0-9a-f]+$' | grep -vc '^gfx000$' || echo 1)"
if [[ "$GPU_COUNT" -lt 1 ]]; then GPU_COUNT=1; fi
echo "Detected AMD GPU count (agent enumerator): $GPU_COUNT"

echo "--- 20K funcs: 1x AMD GPU + compare rustc ---"
"$BIN" bench --funcs 20000 --compare-rustc --backend hip --gpus 0
if [[ "$GPU_COUNT" -gt 1 ]]; then
    echo "--- 20K funcs: ALL AMD GPUs ---"
    "$BIN" bench --funcs 20000 --backend hip --gpus all
fi
echo "--- 20K funcs: CPU ---"
"$BIN" bench --funcs 20000 --backend cpu

for nf in 100000 500000; do
    if [[ "$GPU_COUNT" -gt 1 ]]; then
        echo "--- ${nf} funcs: ALL AMD GPUs ---"
        "$BIN" bench --funcs "$nf" --backend hip --gpus all
    fi
    echo "--- ${nf} funcs: 1x AMD GPU ---"
    "$BIN" bench --funcs "$nf" --backend hip --gpus 0
    echo "--- ${nf} funcs: CPU ---"
    "$BIN" bench --funcs "$nf" --backend cpu
done

if [[ -n "$CORPUS_DIR" && -d "$CORPUS_DIR" ]]; then
    echo "--- Corpus: $CORPUS_DIR ---"
    if [[ "$GPU_COUNT" -gt 1 ]]; then
        "$BIN" corpus "$CORPUS_DIR" --backend hip --gpus all
    fi
    "$BIN" corpus "$CORPUS_DIR" --backend hip --gpus 0
    "$BIN" corpus "$CORPUS_DIR" --backend cpu
fi

echo "=== DONE: AMD HIP Vast.ai verification complete ==="
