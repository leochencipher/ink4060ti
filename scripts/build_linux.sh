#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." >/dev/null 2>&1 && pwd -P)"

BUILD_DIR="$REPO_ROOT/build"
ARCHS="${INK4060_CUDA_ARCHS:-89;120a}"
CLEAN=0

usage() {
    cat <<EOF
Usage: $(basename -- "${BASH_SOURCE[0]}") [options]

Options:
  --build-dir <dir>   CMake build directory (default: $REPO_ROOT/build)
  --arch <list>       Semicolon-separated CUDA architectures (default: 89;120a)
  --clean             Remove the build directory before configuring
  -h, --help          Show this help

Environment:
  INK4060_CUDA_ARCHS  Default value for --arch
  CUDA_HOME           CUDA Toolkit root used to find bin/nvcc
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)
            [[ $# -ge 2 ]] || { echo "error: --build-dir requires a value" >&2; exit 2; }
            BUILD_DIR="$2"
            shift 2
            ;;
        --build-dir=*)
            BUILD_DIR="${1#*=}"
            shift
            ;;
        --arch)
            [[ $# -ge 2 ]] || { echo "error: --arch requires a value" >&2; exit 2; }
            ARCHS="$2"
            shift 2
            ;;
        --arch=*)
            ARCHS="${1#*=}"
            shift
            ;;
        --clean)
            CLEAN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$BUILD_DIR" != /* ]]; then
    BUILD_DIR="$PWD/$BUILD_DIR"
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "error: cmake not found. Install CMake 3.24 or newer (e.g. sudo apt install cmake)." >&2
    exit 1
fi

find_nvcc() {
    local candidate
    for candidate in "${CUDA_HOME:-}/bin/nvcc" "${CUDA_PATH:-}/bin/nvcc" /usr/local/cuda/bin/nvcc; do
        if [[ -n "$candidate" && -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    command -v nvcc 2>/dev/null
}

NVCC="$(find_nvcc || true)"
if [[ -z "$NVCC" ]]; then
    cat >&2 <<'EOF'
error: nvcc not found.
CUDA Toolkit 12.8 or newer is required (sm_120a is not supported by older toolkits).
Install it, or point CUDA_HOME at the toolkit root, for example:
  export CUDA_HOME=/usr/local/cuda-12.8
EOF
    exit 1
fi

if command -v ninja >/dev/null 2>&1; then
    GENERATOR="Ninja"
else
    GENERATOR="Unix Makefiles"
fi

if [[ "$CLEAN" == "1" ]]; then
    # A bare "/" would make --build-dir / --clean wipe the filesystem.
    if [[ -n "$BUILD_DIR" && "$BUILD_DIR" != "/" ]]; then
        rm -rf -- "$BUILD_DIR"
    fi
fi

echo "Repository : $REPO_ROOT"
echo "Build dir  : $BUILD_DIR"
echo "Generator  : $GENERATOR"
echo "nvcc       : $NVCC"
echo "CUDA archs : $ARCHS"

cmake -S "$REPO_ROOT" -B "$BUILD_DIR" -G "$GENERATOR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$NVCC" \
    -DCMAKE_CUDA_ARCHITECTURES="$ARCHS"

cmake --build "$BUILD_DIR" --parallel

echo "BUILD SUCCEEDED! ($BUILD_DIR)"
