#!/usr/bin/env bash
# Build AMD HIP kernel code object (.hsaco) from the shared cuda/gpurustc_kernels.cu source.
#
# Usage:
#   ./scripts/build_hip_kernels.sh [--native | --all]
#
# Environment overrides:
#   HIPCC=<path>          Override hipcc binary (default: $ROCM_PATH/bin/hipcc or hipcc)
#   HIP_ARCHS="gfx1100 …" Explicit space-separated AMD gfx target list
#   OUT_PATH=<path>       Output .hsaco path (default: cuda/gpurustc_kernels.hsaco)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT_DIR/cuda/gpurustc_kernels.cu"
OUT="${OUT_PATH:-$ROOT_DIR/cuda/gpurustc_kernels.hsaco}"
MODE="auto"
REPORT_REGS="${HIP_REPORT_REGS:-0}"

for arg in "$@"; do
    case "$arg" in
        --native) MODE="native" ;;
        --all)    MODE="all" ;;
        --report-regs) REPORT_REGS="1" ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument '$arg' (expected --native, --all, or --report-regs)" >&2
            exit 1
            ;;
    esac
done

HIPCC_BIN="${HIPCC:-}"
if [[ -z "$HIPCC_BIN" ]]; then
    if [[ -n "${ROCM_PATH:-}" && -x "${ROCM_PATH}/bin/hipcc" ]]; then
        HIPCC_BIN="${ROCM_PATH}/bin/hipcc"
    elif [[ -x /opt/rocm/bin/hipcc ]]; then
        HIPCC_BIN="/opt/rocm/bin/hipcc"
    elif command -v hipcc >/dev/null 2>&1; then
        HIPCC_BIN="$(command -v hipcc)"
    else
        echo "ERROR: hipcc not found. Install ROCm (or set ROCM_PATH / HIPCC)." >&2
        exit 1
    fi
fi

echo "==> hipcc: $HIPCC_BIN"
"$HIPCC_BIN" --version | head -n 3

detect_native_archs() {
    local found=""
    if command -v rocm_agent_enumerator >/dev/null 2>&1; then
        found="$(rocm_agent_enumerator -t GPU 2>/dev/null | grep -E '^gfx[0-9a-f]+$' | grep -v '^gfx000$' | sort -u | tr '\n' ' ' || true)"
    fi
    if [[ -z "${found// }" && -x /opt/rocm/bin/rocm_agent_enumerator ]]; then
        found="$(/opt/rocm/bin/rocm_agent_enumerator -t GPU 2>/dev/null | grep -E '^gfx[0-9a-f]+$' | grep -v '^gfx000$' | sort -u | tr '\n' ' ' || true)"
    fi
    if [[ -z "${found// }" ]] && command -v rocminfo >/dev/null 2>&1; then
        found="$(rocminfo 2>/dev/null | awk '/^\s*Name:\s+gfx[0-9a-f]+$/{print $2}' | grep -v '^gfx000$' | sort -u | tr '\n' ' ' || true)"
    fi
    echo "$found"
}

check_arch_supported() {
    local arch="$1"
    local tmp_src tmp_out
    tmp_src="$(mktemp --suffix=.hip)"
    tmp_out="$(mktemp --suffix=.hsaco)"
    echo '__global__ void _probe() {}' > "$tmp_src"
    if "$HIPCC_BIN" --genco -O1 -x hip -D__HIP_PLATFORM_AMD__ --offload-arch="$arch" "$tmp_src" -o "$tmp_out" >/dev/null 2>&1; then
        rm -f "$tmp_src" "$tmp_out"
        return 0
    fi
    rm -f "$tmp_src" "$tmp_out"
    return 1
}

ARCH_LIST=()
if [[ -n "${HIP_ARCHS:-}" ]]; then
    read -r -a ARCH_LIST <<< "$HIP_ARCHS"
elif [[ "$MODE" == "native" || "$MODE" == "auto" ]]; then
    NATIVE="$(detect_native_archs)"
    if [[ -n "${NATIVE// }" ]]; then
        read -r -a ARCH_LIST <<< "$NATIVE"
        echo "==> Auto-detected native AMD GPU arch(s): ${ARCH_LIST[*]}"
    fi
fi

if [[ "${#ARCH_LIST[@]}" -eq 0 ]]; then
    CANDIDATES=(gfx908 gfx90a gfx942 gfx1030 gfx1031 gfx1032 gfx1100 gfx1101 gfx1102 gfx1200 gfx1201)
    echo "==> Probing supported multi-arch targets for installed hipcc..."
    for a in "${CANDIDATES[@]}"; do
        if check_arch_supported "$a"; then
            ARCH_LIST+=("$a")
        else
            echo "    skip unsupported target: $a"
        fi
    done
fi

if [[ "${#ARCH_LIST[@]}" -eq 0 ]]; then
    echo "ERROR: no supported AMD gfx offload targets found." >&2
    exit 1
fi

ARCH_FLAGS=()
for a in "${ARCH_LIST[@]}"; do
    ARCH_FLAGS+=("--offload-arch=$a")
done

EXTRA_FLAGS=()
if [[ "$REPORT_REGS" == "1" ]]; then
    EXTRA_FLAGS+=("-Rpass-analysis=kernel-resource-usage")
fi

echo "==> Building $OUT"
echo "    source:  $SRC"
echo "    targets: ${ARCH_LIST[*]}"
if [[ "$REPORT_REGS" == "1" ]]; then
    echo "    flags:   -Rpass-analysis=kernel-resource-usage"
fi

"$HIPCC_BIN" --genco -O3 -x hip -D__HIP_PLATFORM_AMD__ "${EXTRA_FLAGS[@]}" "${ARCH_FLAGS[@]}" "$SRC" -o "$OUT"

SIZE="$(stat -c%s "$OUT" 2>/dev/null || wc -c < "$OUT")"
echo "==> OK: $OUT ($SIZE bytes)"
