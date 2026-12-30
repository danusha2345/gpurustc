#!/usr/bin/env bash
# Turnkey Vast.ai / SaladCloud / Linux AMD ROCm verification & CUDA-parity benchmark script.
#
# Usage:
#   ./scripts/vast_amd_test.sh [--all-archs] [--corpus /path/to/repo] [--full-cuda-suite /path/to/dir]
#
# Steps:
#   1. Print ROCm, GPU, and CPU info
#   2. Ensure rustc/cargo are installed (auto-installs rustup stable if missing)
#   3. Build cuda/gpurustc_kernels.hsaco via scripts/build_hip_kernels.sh --report-regs
#   4. Run cargo test --workspace (incl. native SysV x86-64 JIT tests) && cargo build --release
#   5. Run gpurustc doctor (verifies fib(20) == 6765 live SysV JIT + GPU/CPU bit-exact parity)
#   6. Run --backend verify checks (fib.rs, 20K --verify-exec, real rustc --emit=mir live JIT, ripgrep)
#   7. Run cold-cache & warm benchmarks + all 9 CUDA repos + Mega 9x + RUSTC_WRAPPER cargo check
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BUILD_MODE="--native"
CORPUS_DIR=""
FULL_SUITE_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --all-archs) BUILD_MODE="--all"; shift ;;
        --corpus)
            if [[ $# -lt 2 ]]; then echo "ERROR: --corpus requires a directory" >&2; exit 1; fi
            CORPUS_DIR="$2"; shift 2 ;;
        --full-cuda-suite)
            if [[ $# -lt 2 ]]; then echo "ERROR: --full-cuda-suite requires a directory" >&2; exit 1; fi
            FULL_SUITE_DIR="$2"; shift 2 ;;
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
hipcc --version | head -n 3 || { echo "ERROR: hipcc not found — pick a ROCm image (e.g. rocm/dev-ubuntu-24.04)." >&2; exit 1; }

echo "=== [2/7] Rust Toolchain ==="
if ! command -v cargo >/dev/null 2>&1; then
    echo "Installing rustup stable (minimal profile)..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    # shellcheck source=/dev/null
    source "$HOME/.cargo/env"
fi
rustc --version
cargo --version

echo "=== [3/7] Build AMD HIP Kernel Object (.hsaco) + Reg/Scratch Report ==="
chmod +x scripts/build_hip_kernels.sh
./scripts/build_hip_kernels.sh "$BUILD_MODE" --report-regs

echo "=== [4/7] Test & Release Build ==="
cargo test --workspace
cargo build --release --workspace
BIN="$ROOT_DIR/target/release/gpurustc"

echo "=== [5/7] gpurustc doctor ==="
"$BIN" doctor

if [[ -n "$FULL_SUITE_DIR" ]]; then
    echo "=== [5b/7] Cloning 9 CUDA Benchmark Repos into $FULL_SUITE_DIR ==="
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

"$BIN" compile examples/fib.rs -o "$TMP_DIR/fib.o" --emit elf --backend verify --gpu-backend hip --gpus all
"$BIN" bench --funcs 20000 --backend verify --verify-exec --gpu-backend hip --gpus all

if [[ -f benchmarks/sha256_mix.rs ]]; then
    rustc --crate-type lib --emit=mir -O benchmarks/sha256_mix.rs -o "$TMP_DIR/sha256_mix.mir"
    OUT_SHA="$("$BIN" mir-compile "$TMP_DIR/sha256_mix.mir" --fn bench_hash --arg 16 --arg 42 -o "$TMP_DIR/sha256_mix.o" --emit elf --backend hip --gpus all)"
    echo "$OUT_SHA"
    echo "$OUT_SHA" | grep -q "bench_hash(\[16, 42\]) = -5720842180902144626" || { echo "ERROR: sha256_mix JIT mismatch!" >&2; exit 1; }
fi

if [[ -f benchmarks/dct_sad_4x4.rs ]]; then
    rustc --crate-type lib --emit=mir -O benchmarks/dct_sad_4x4.rs -o "$TMP_DIR/dct_sad_4x4.mir"
    OUT_DCT="$("$BIN" mir-compile "$TMP_DIR/dct_sad_4x4.mir" --fn bench_video_kernel --arg 64 --arg 1337 -o "$TMP_DIR/dct_sad_4x4.o" --emit elf --backend hip --gpus all)"
    echo "$OUT_DCT"
    echo "$OUT_DCT" | grep -q "bench_video_kernel(\[64, 1337\]) = 98941" || { echo "ERROR: dct_sad_4x4 JIT mismatch!" >&2; exit 1; }
fi

RG_DIR=""
if [[ -n "$FULL_SUITE_DIR" && -d "$FULL_SUITE_DIR/ripgrep" ]]; then
    RG_DIR="$FULL_SUITE_DIR/ripgrep"
elif [[ -n "$CORPUS_DIR" && -d "$CORPUS_DIR" ]]; then
    RG_DIR="$CORPUS_DIR"
fi

if [[ -n "$RG_DIR" ]]; then
    echo "--- Verify Corpus: $RG_DIR ---"
    "$BIN" corpus "$RG_DIR" --backend verify --gpu-backend hip --gpus 0
fi

echo "=== [7/7] Cold-Cache & Warm Benchmarks (AMD HIP vs CPU) ==="
export HIP_CACHE_DISABLE=1
export CARGO_INCREMENTAL=0
rm -rf "$HOME/.cache/amd_comgr" "$HOME/.cache/mesa_shader_cache" 2>/dev/null || true

GPU_COUNT="$(rocm_agent_enumerator -t GPU 2>/dev/null | grep -E '^gfx[0-9a-f]+$' | grep -vc '^gfx000$' || echo 1)"
if [[ "$GPU_COUNT" -lt 1 ]]; then GPU_COUNT=1; fi
echo "Detected AMD GPU count (agent enumerator): $GPU_COUNT"

echo "--- 20K funcs (cold): 1x AMD GPU + compare rustc + verify-exec ---"
"$BIN" bench --funcs 20000 --compare-rustc --verify-exec --backend hip --gpus 0
if [[ "$GPU_COUNT" -gt 1 ]]; then
    echo "--- 20K funcs (cold): ALL AMD GPUs ---"
    "$BIN" bench --funcs 20000 --verify-exec --backend hip --gpus all
fi
echo "--- 20K funcs: CPU ---"
"$BIN" bench --funcs 20000 --backend cpu

for nf in 100000 500000; do
    if [[ "$GPU_COUNT" -gt 1 ]]; then
        echo "--- ${nf} funcs (cold): ALL AMD GPUs ---"
        GPURUSTC_PROFILE=1 "$BIN" bench --funcs "$nf" --verify-exec --backend hip --gpus all
    fi
    echo "--- ${nf} funcs (cold): 1x AMD GPU ---"
    GPURUSTC_PROFILE=1 "$BIN" bench --funcs "$nf" --verify-exec --backend hip --gpus 0
    echo "--- ${nf} funcs (warm): 1x AMD GPU ---"
    GPURUSTC_PROFILE=1 "$BIN" bench --funcs "$nf" --backend hip --gpus 0
    echo "--- ${nf} funcs: CPU ---"
    "$BIN" bench --funcs "$nf" --backend cpu
done

if [[ -n "$FULL_SUITE_DIR" && -d "$FULL_SUITE_DIR" ]]; then
    echo "--- Full 9-Repo CUDA Benchmark Suite ---"
    for repo in ruff bevy rust-analyzer nushell tokio ripgrep regex hashbrown serde; do
        if [[ -d "$FULL_SUITE_DIR/$repo" ]]; then
            echo ">>> REPO=$repo (1x GPU)"
            "$BIN" corpus "$FULL_SUITE_DIR/$repo" --backend hip --gpus 0
            echo ">>> REPO=$repo (CPU)"
            "$BIN" corpus "$FULL_SUITE_DIR/$repo" --backend cpu
        fi
    done
    echo ">>> REPO=mega_9x (1x GPU)"
    if [[ "$GPU_COUNT" -gt 1 ]]; then
        "$BIN" corpus "$FULL_SUITE_DIR" --backend hip --gpus all
    fi
    GPURUSTC_PROFILE=1 "$BIN" corpus "$FULL_SUITE_DIR" --backend hip --gpus 0
    echo ">>> REPO=mega_9x (CPU)"
    "$BIN" corpus "$FULL_SUITE_DIR" --backend cpu
elif [[ -n "$CORPUS_DIR" && -d "$CORPUS_DIR" ]]; then
    echo "--- Corpus: $CORPUS_DIR ---"
    if [[ "$GPU_COUNT" -gt 1 ]]; then
        "$BIN" corpus "$CORPUS_DIR" --backend hip --gpus all
    fi
    "$BIN" corpus "$CORPUS_DIR" --backend hip --gpus 0
    "$BIN" corpus "$CORPUS_DIR" --backend cpu
fi

if [[ -n "$RG_DIR" && -f "$RG_DIR/Cargo.toml" ]]; then
    echo "--- RUSTC_WRAPPER cargo check Offload Test ($RG_DIR) ---"
    OFFLOAD_LOG="$TMP_DIR/ripgrep_offload.ndjson"
    RUSTC_WRAPPER="$BIN" \
    GPURUSTC_MIR_OFFLOAD=1 \
    GPURUSTC_GPU_BACKEND=hip \
    GPURUSTC_SUMMARY_LOG="$OFFLOAD_LOG" \
    CARGO_TARGET_DIR="$TMP_DIR/rg_target" \
    cargo check --manifest-path "$RG_DIR/Cargo.toml" --offline 2>/dev/null \
        || RUSTC_WRAPPER="$BIN" \
           GPURUSTC_MIR_OFFLOAD=1 \
           GPURUSTC_GPU_BACKEND=hip \
           GPURUSTC_SUMMARY_LOG="$OFFLOAD_LOG" \
           CARGO_TARGET_DIR="$TMP_DIR/rg_target" \
           cargo check --manifest-path "$RG_DIR/Cargo.toml"
    if [[ -f "$OFFLOAD_LOG" ]]; then
        "$BIN" cargo-stats "$OFFLOAD_LOG"
    else
        echo "  [NOTE] No offload NDJSON written"
    fi
fi

echo "=== DONE: AMD HIP verification & CUDA-parity suite complete ==="
