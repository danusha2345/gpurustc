#!/usr/bin/env bash
# Self-contained Linux x64 release build & packaging script for gpurustc.
#
# Usage:
#   ./scripts/build_linux_release.sh [version]
#
# Environment overrides:
#   REBUILD_KERNELS=1   Force rebuilding cuda/gpurustc_kernels.fatbin via nvcc
#   OUT_DIR=<dir>       Output directory (default: target/release-dist)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Resolve workspace version from Cargo.toml unless explicitly passed.
if [[ $# -ge 1 && -n "$1" ]]; then
    VERSION="$1"
else
    VERSION="$(awk '
        /^\[workspace\.package\]/ { in_ws=1; next }
        /^\[/ { in_ws=0 }
        in_ws && /^version[[:space:]]*=/ {
            gsub(/^[^"]*"|".*$/, "", $0)
            print $0
            exit
        }
    ' "$ROOT_DIR/Cargo.toml")"
fi

if [[ -z "$VERSION" ]]; then
    echo "ERROR: could not determine workspace version from Cargo.toml" >&2
    exit 1
fi

ARCH="$(uname -m)"
OS="$(uname -s)"
if [[ "$OS" != "Linux" || "$ARCH" != "x86_64" ]]; then
    echo "WARNING: building on ${OS}/${ARCH} (intended for Linux x86_64)." >&2
fi

PKG_NAME="gpurustc-v${VERSION}-linux-x64"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/target/release-dist}"
STAGE_DIR="$OUT_DIR/$PKG_NAME"
ARCHIVE_PATH="$OUT_DIR/${PKG_NAME}.tar.gz"
SHA_PATH="$OUT_DIR/SHA256SUMS.txt"

echo "==> gpurustc Linux x64 release build (v${VERSION})"
echo "    root:    $ROOT_DIR"
echo "    staging: $STAGE_DIR"
echo "    archive: $ARCHIVE_PATH"

# 1. Verify or build CUDA fatbin kernel bundle.
FATBIN_SRC="$ROOT_DIR/cuda/gpurustc_kernels.fatbin"
if [[ "${REBUILD_KERNELS:-0}" == "1" || ! -f "$FATBIN_SRC" ]]; then
    if command -v nvcc >/dev/null 2>&1; then
        echo "==> Building CUDA kernels with nvcc..."
        nvcc -fatbin -O3 \
            -gencode arch=compute_75,code=sm_75 \
            -gencode arch=compute_80,code=sm_80 \
            -gencode arch=compute_86,code=sm_86 \
            -gencode arch=compute_89,code=sm_89 \
            -gencode arch=compute_90,code=sm_90 \
            -gencode arch=compute_100,code=sm_100 \
            -gencode arch=compute_120,code=sm_120 \
            -gencode arch=compute_75,code=compute_75 \
            "$ROOT_DIR/cuda/gpurustc_kernels.cu" \
            -o "$FATBIN_SRC"
    elif [[ ! -f "$FATBIN_SRC" ]]; then
        echo "ERROR: $FATBIN_SRC not found and nvcc is not in PATH" >&2
        exit 1
    fi
fi

# 2. Run full workspace test suite.
echo "==> Running cargo test --workspace..."
cargo test --workspace

# 3. Build release binary.
echo "==> Building gpurustc release binary..."
cargo build --release -p gpurustc-cli

BIN_SRC="$ROOT_DIR/target/release/gpurustc"
if [[ ! -f "$BIN_SRC" ]]; then
    echo "ERROR: expected release binary not found at $BIN_SRC" >&2
    exit 1
fi

# 4. Stage release archive contents.
echo "==> Staging $PKG_NAME..."
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/docs" "$STAGE_DIR/examples" "$STAGE_DIR/cuda" "$STAGE_DIR/scripts"

cp "$BIN_SRC" "$STAGE_DIR/gpurustc"
chmod +x "$STAGE_DIR/gpurustc"
cp "$FATBIN_SRC" "$STAGE_DIR/gpurustc_kernels.fatbin"
cp "$ROOT_DIR/cuda/gpurustc_kernels.cu" "$STAGE_DIR/cuda/gpurustc_kernels.cu"
cp "$ROOT_DIR/scripts/build_hip_kernels.sh" "$STAGE_DIR/scripts/build_hip_kernels.sh"
chmod +x "$STAGE_DIR/scripts/build_hip_kernels.sh"
cp "$ROOT_DIR/README.md" "$STAGE_DIR/README.md"
cp "$ROOT_DIR/docs/RUSTC_INTEGRATION.md" "$STAGE_DIR/docs/RUSTC_INTEGRATION.md"
cp "$ROOT_DIR/docs/AMD_HIP.md" "$STAGE_DIR/docs/AMD_HIP.md"
cp -r "$ROOT_DIR/examples/." "$STAGE_DIR/examples/"

# 5. Package tarball and generate SHA256SUMS.txt.
echo "==> Creating $(basename "$ARCHIVE_PATH")..."
mkdir -p "$OUT_DIR"
rm -f "$ARCHIVE_PATH"
tar -C "$OUT_DIR" -czf "$ARCHIVE_PATH" "$PKG_NAME"

echo "==> Generating SHA256SUMS.txt..."
(
    cd "$OUT_DIR"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$(basename "$ARCHIVE_PATH")" > "$SHA_PATH"
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$(basename "$ARCHIVE_PATH")" > "$SHA_PATH"
    else
        echo "ERROR: neither sha256sum nor shasum found in PATH" >&2
        exit 1
    fi
)

echo "==> Release package ready:"
ls -lh "$ARCHIVE_PATH" "$SHA_PATH"
cat "$SHA_PATH"
