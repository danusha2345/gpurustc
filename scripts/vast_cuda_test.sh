#!/usr/bin/env bash
# Turnkey SaladCloud / Vast.ai / Linux NVIDIA CUDA verification & 9-repo benchmark script
# (exact mirror of scripts/vast_amd_test.sh, compatible with scripts/summarize_amd_log.py).
#
# Usage:
#   ./scripts/vast_cuda_test.sh [--full-cuda-suite /path/to/dir]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

FULL_SUITE_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --full-cuda-suite)
            if [[ $# -lt 2 ]]; then echo "ERROR: --full-cuda-suite requires a directory" >&2; exit 1; fi
            FULL_SUITE_DIR="$2"; shift 2 ;;
        *)
            echo "ERROR: unknown argument '$1'" >&2
            exit 1 ;;
    esac
done

echo "=== [1/7] System & NVIDIA CUDA Hardware Info ==="
lscpu | grep -E 'Model name|CPU\(s\):|Thread|Core' || true
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true
nvcc --version | grep -E 'release|Cuda' || true

echo "=== [2/7] Rust Toolchain ==="
if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    # shellcheck source=/dev/null
    source "$HOME/.cargo/env"
fi
rustc --version
cargo --version

echo "=== [3/7] Build Native CUDA Fatbin (SASS + PTX) ==="
CCAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.[:space:]' || true)"
OUT_FATBIN="$ROOT_DIR/cuda/gpurustc_kernels.fatbin"
if [[ -n "$CCAP" ]] && command -v nvcc >/dev/null 2>&1; then
    echo "Building native CUDA fatbin for sm_${CCAP}..."
    if nvcc -O3 --fatbin \
        -gencode "arch=compute_${CCAP},code=sm_${CCAP}" \
        -gencode "arch=compute_${CCAP},code=compute_${CCAP}" \
        "$ROOT_DIR/cuda/gpurustc_kernels.cu" -o "$OUT_FATBIN"; then
        SZ="$(stat -c%s "$OUT_FATBIN")"
        echo "==> OK: $OUT_FATBIN ($SZ bytes, native sm_${CCAP})"
    else
        echo "Native sm_${CCAP} failed, falling back to compute_80 PTX..."
        nvcc -O3 --fatbin -gencode arch=compute_80,code=compute_80 "$ROOT_DIR/cuda/gpurustc_kernels.cu" -o "$OUT_FATBIN"
        SZ="$(stat -c%s "$OUT_FATBIN")"
        echo "==> OK: $OUT_FATBIN ($SZ bytes, compute_80 PTX)"
    fi
fi

echo "=== [4/7] Test & Release Build ==="
cargo test --workspace
cargo build --release --workspace
BIN="$ROOT_DIR/target/release/gpurustc"

echo "=== [5/7] gpurustc doctor ==="
"$BIN" doctor

if [[ -n "$FULL_SUITE_DIR" ]]; then
    echo "=== [5b/7] Cloning 9 Benchmark Repos into $FULL_SUITE_DIR ==="
    mkdir -p "$FULL_SUITE_DIR"
    export FULL_SUITE_DIR
    cat <<'REPOS' | xargs -P 4 -n 2 bash -c '
        set -euo pipefail
        name="$1"; url="$2"; dst="$FULL_SUITE_DIR/$name"
        if [[ -d "$dst/.git" ]]; then
            echo "  [SKIP] $name (already present)"
        else
            git clone --depth=1 --single-branch -q "$url" "$dst"
            echo "  [CLONE OK] $name"
        fi
    ' _
ruff https://github.com/astral-sh/ruff.git
bevy https://github.com/bevyengine/bevy.git
rust-analyzer https://github.com/rust-lang/rust-analyzer.git
nushell https://github.com/nushell/nushell.git
tokio https://github.com/tokio-rs/tokio.git
ripgrep https://github.com/BurntSushi/ripgrep.git
regex https://github.com/rust-lang/regex.git
hashbrown https://github.com/rust-lang/hashbrown.git
serde https://github.com/serde-rs/serde.git
REPOS
fi

echo "=== [6/7] Bit-Exact & Live SysV x86-64 JIT Verification (--backend verify) ==="
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

"$BIN" compile examples/fib.rs -o "$TMP_DIR/fib.o" --emit elf --backend verify --gpu-backend cuda --gpus all
"$BIN" bench --funcs 20000 --backend verify --verify-exec --gpu-backend cuda --gpus all

if [[ -f benchmarks/sha256_mix.rs ]]; then
    rustc --crate-type lib --emit=mir -O benchmarks/sha256_mix.rs -o "$TMP_DIR/sha256_mix.mir"
    OUT_SHA="$("$BIN" mir-compile "$TMP_DIR/sha256_mix.mir" --fn bench_hash --arg 16 --arg 42 -o "$TMP_DIR/sha256_mix.o" --emit elf --backend cuda --gpus all)"
    echo "$OUT_SHA"
    echo "$OUT_SHA" | grep -q "bench_hash(\[16, 42\]) = -5720842180902144626" || { echo "ERROR: sha256_mix JIT mismatch!" >&2; exit 1; }
fi

if [[ -f benchmarks/dct_sad_4x4.rs ]]; then
    rustc --crate-type lib --emit=mir -O benchmarks/dct_sad_4x4.rs -o "$TMP_DIR/dct_sad_4x4.mir"
    OUT_DCT="$("$BIN" mir-compile "$TMP_DIR/dct_sad_4x4.mir" --fn bench_video_kernel --arg 64 --arg 1337 -o "$TMP_DIR/dct_sad_4x4.o" --emit elf --backend cuda --gpus all)"
    echo "$OUT_DCT"
    echo "$OUT_DCT" | grep -q "bench_video_kernel(\[64, 1337\]) = 98941" || { echo "ERROR: dct_sad_4x4 JIT mismatch!" >&2; exit 1; }
fi

RG_DIR=""
if [[ -n "$FULL_SUITE_DIR" && -d "$FULL_SUITE_DIR/ripgrep" ]]; then
    RG_DIR="$FULL_SUITE_DIR/ripgrep"
fi
if [[ -n "$RG_DIR" ]]; then
    echo "--- Verify Corpus: $RG_DIR ---"
    "$BIN" corpus "$RG_DIR" --backend verify --gpu-backend cuda --gpus 0
fi

echo "=== [7/7] Cold-Cache & Warm Benchmarks (NVIDIA CUDA vs CPU) ==="
export CUDA_CACHE_DISABLE=1
export CARGO_INCREMENTAL=0

echo "--- 20K funcs (cold): 1x CUDA GPU + compare rustc + verify-exec ---"
"$BIN" bench --funcs 20000 --compare-rustc --verify-exec --backend cuda --gpus 0
echo "--- 20K funcs: CPU ---"
"$BIN" bench --funcs 20000 --backend cpu

for nf in 100000 500000; do
    echo "--- ${nf} funcs (cold): 1x CUDA GPU ---"
    GPURUSTC_PROFILE=1 "$BIN" bench --funcs "$nf" --verify-exec --backend cuda --gpus 0
    echo "--- ${nf} funcs (warm): 1x CUDA GPU ---"
    GPURUSTC_PROFILE=1 "$BIN" bench --funcs "$nf" --verify-exec --backend cuda --gpus 0
    echo "--- ${nf} funcs: CPU ---"
    "$BIN" bench --funcs "$nf" --backend cpu
done

if [[ -n "$FULL_SUITE_DIR" && -d "$FULL_SUITE_DIR" ]]; then
    echo "--- Full 9-Repo Benchmark Suite ---"
    for repo in ruff bevy rust-analyzer nushell tokio ripgrep regex hashbrown serde; do
        if [[ -d "$FULL_SUITE_DIR/$repo" ]]; then
            echo ">>> REPO=$repo (1x GPU)"
            "$BIN" corpus "$FULL_SUITE_DIR/$repo" --backend cuda --gpus 0
            echo ">>> REPO=$repo (CPU)"
            "$BIN" corpus "$FULL_SUITE_DIR/$repo" --backend cpu
        fi
    done
    echo ">>> REPO=mega_9x (1x GPU)"
    GPURUSTC_PROFILE=1 "$BIN" corpus "$FULL_SUITE_DIR" --backend cuda --gpus 0
    echo ">>> REPO=mega_9x (CPU)"
    "$BIN" corpus "$FULL_SUITE_DIR" --backend cpu
fi

if [[ -n "$RG_DIR" && -f "$RG_DIR/Cargo.toml" ]]; then
    echo "--- RUSTC_WRAPPER cargo check Offload Test ($RG_DIR) ---"
    OFFLOAD_LOG="$TMP_DIR/ripgrep_offload.ndjson"
    RUSTC_WRAPPER="$BIN" \
    GPURUSTC_MIR_OFFLOAD=1 \
    GPURUSTC_GPU_BACKEND=cuda \
    GPURUSTC_SUMMARY_LOG="$OFFLOAD_LOG" \
    CARGO_TARGET_DIR="$TMP_DIR/rg_target" \
    cargo check --manifest-path "$RG_DIR/Cargo.toml" --offline 2>/dev/null \
        || RUSTC_WRAPPER="$BIN" \
           GPURUSTC_MIR_OFFLOAD=1 \
           GPURUSTC_GPU_BACKEND=cuda \
           GPURUSTC_SUMMARY_LOG="$OFFLOAD_LOG" \
           CARGO_TARGET_DIR="$TMP_DIR/rg_target" \
           cargo check --manifest-path "$RG_DIR/Cargo.toml"
    if [[ -f "$OFFLOAD_LOG" ]]; then
        "$BIN" cargo-stats "$OFFLOAD_LOG"
    fi
fi

echo "=== DONE: NVIDIA CUDA verification & 9-repo suite complete ==="
