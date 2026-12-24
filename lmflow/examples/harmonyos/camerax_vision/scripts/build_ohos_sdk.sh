#!/usr/bin/env bash
# Cross-build the static LMFlow SDK (liblmflow_core.a + liblmflow_kernels.a +
# headers + lmflowConfig.cmake) for HarmonyOS / OpenHarmony using the OHOS
# Native SDK toolchain and stable Rust's OHOS target.
#
# Output layout (default):
#   <demo>/entry/libs/lmflow-sdk/<abi>/
#     include/lmflow/*.h[pp]
#     lib/liblmflow_core.a
#     lib/liblmflow_kernels.a
#     lib/cmake/lmflow/lmflowConfig.cmake
#
# Usage:
#   OHOS_NATIVE_HOME=/path/to/ohos-sdk/native ./scripts/build_ohos_sdk.sh
#   ./scripts/build_ohos_sdk.sh --ndk /path/to/ohos-sdk/native --abi arm64-v8a
#
# Requirements:
#   - OpenHarmony / HarmonyOS Native SDK (API 12+ recommended for CameraKit +
#     OH_ImageReceiverNative C APIs; verified on OpenHarmony 5.1.0 / API 18).
#   - Rust stable toolchain with the corresponding OHOS target installed
#     (e.g. 'rustup target add aarch64-unknown-linux-ohos').
#   - CMake 3.18+ and Ninja (falls back to the SDK's bundled cmake/ninja when
#     available).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${DEMO_DIR}/../../../.." && pwd)"

ABI="arm64-v8a"
BUILD_TYPE="Release"
STL="c++_shared"
OHOS_NDK=""
OUT_DIR=""
BUILD_DIR=""
SKIP_RUSTUP=0

usage() {
  cat <<'EOF'
Usage: build_ohos_sdk.sh [options]

Options:
  --ndk <path>         Path to OHOS Native SDK root (contains build/cmake/ohos.toolchain.cmake).
                       Defaults to $OHOS_NATIVE_HOME, $OHOS_NDK_HOME, or $OHOS_SDK_HOME/native.
  --abi <abi>          Target OHOS ABI: arm64-v8a (default), x86_64, or armeabi-v7a.
  --stl <stl>          OHOS C++ STL: c++_shared (default, matches DevEco) or c++_static.
  --build-type <type>  CMake build type: Release (default), RelWithDebInfo, or Debug.
  --output <dir>       Install prefix for the SDK (default: entry/libs/lmflow-sdk/<abi>).
  --build-dir <dir>    Intermediate CMake build directory (default: /tmp/lmflow-ohos-sdk-build-<abi>).
  --skip-rustup        Do not invoke 'rustup target add' automatically.
  -h, --help           Show this help text.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ndk) OHOS_NDK="$2"; shift 2 ;;
    --abi) ABI="$2"; shift 2 ;;
    --stl) STL="$2"; shift 2 ;;
    --build-type) BUILD_TYPE="$2"; shift 2 ;;
    --output) OUT_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --skip-rustup) SKIP_RUSTUP=1; shift ;;
    -h|--help) usage; exit 0 ;;
    arm64-v8a|x86_64|armeabi-v7a) ABI="$1"; shift ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${OHOS_NDK}" ]]; then
  if [[ -n "${OHOS_NATIVE_HOME:-}" ]]; then
    OHOS_NDK="${OHOS_NATIVE_HOME}"
  elif [[ -n "${OHOS_NDK_HOME:-}" ]]; then
    OHOS_NDK="${OHOS_NDK_HOME}"
  elif [[ -n "${OHOS_SDK_HOME:-}" && -d "${OHOS_SDK_HOME}/native" ]]; then
    OHOS_NDK="${OHOS_SDK_HOME}/native"
  fi
fi

if [[ -z "${OHOS_NDK}" || ! -f "${OHOS_NDK}/build/cmake/ohos.toolchain.cmake" ]]; then
  echo "error: OHOS Native SDK not found. Set OHOS_NATIVE_HOME or pass --ndk <path>/native." >&2
  echo "       Expected: <ndk>/build/cmake/ohos.toolchain.cmake" >&2
  exit 1
fi

OHOS_NDK="$(cd "${OHOS_NDK}" && pwd)"
TOOLCHAIN_FILE="${OHOS_NDK}/build/cmake/ohos.toolchain.cmake"
LLVM_BIN="${OHOS_NDK}/llvm/bin"

case "${ABI}" in
  arm64-v8a)
    RUST_TARGET="aarch64-unknown-linux-ohos"
    CLANG_TRIPLE="aarch64-unknown-linux-ohos"
    CARGO_ENV_TRIPLE="AARCH64_UNKNOWN_LINUX_OHOS"
    CC_ENV_TRIPLE="aarch64_unknown_linux_ohos"
    ;;
  x86_64)
    RUST_TARGET="x86_64-unknown-linux-ohos"
    CLANG_TRIPLE="x86_64-unknown-linux-ohos"
    CARGO_ENV_TRIPLE="X86_64_UNKNOWN_LINUX_OHOS"
    CC_ENV_TRIPLE="x86_64_unknown_linux_ohos"
    ;;
  armeabi-v7a)
    RUST_TARGET="armv7-unknown-linux-ohos"
    CLANG_TRIPLE="armv7-unknown-linux-ohos"
    CARGO_ENV_TRIPLE="ARMV7_UNKNOWN_LINUX_OHOS"
    CC_ENV_TRIPLE="armv7_unknown_linux_ohos"
    ;;
  *)
    echo "error: unsupported OHOS ABI '${ABI}' (expected arm64-v8a, x86_64, or armeabi-v7a)" >&2
    exit 2
    ;;
esac

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${DEMO_DIR}/entry/libs/lmflow-sdk/${ABI}"
fi
if [[ -z "${BUILD_DIR}" ]]; then
  BUILD_DIR="/tmp/lmflow-ohos-sdk-build-${ABI}"
fi

CLANG_CC="${LLVM_BIN}/${CLANG_TRIPLE}-clang"
CLANG_CXX="${LLVM_BIN}/${CLANG_TRIPLE}-clang++"
LLVM_AR="${LLVM_BIN}/llvm-ar"

if [[ ! -x "${CLANG_CC}" || ! -x "${CLANG_CXX}" ]]; then
  echo "error: expected OHOS clang wrapper at ${CLANG_CC}" >&2
  exit 1
fi

CMAKE_BIN=""
if [[ -x "${OHOS_NDK}/build-tools/cmake/bin/cmake" ]]; then
  CMAKE_BIN="${OHOS_NDK}/build-tools/cmake/bin/cmake"
elif command -v cmake >/dev/null 2>&1; then
  CMAKE_BIN="$(command -v cmake)"
fi
if [[ -z "${CMAKE_BIN}" ]]; then
  echo "error: cmake not found in ${OHOS_NDK}/build-tools/cmake/bin or PATH" >&2
  exit 1
fi

NINJA_BIN=""
if [[ -x "${OHOS_NDK}/build-tools/cmake/bin/ninja" ]]; then
  NINJA_BIN="${OHOS_NDK}/build-tools/cmake/bin/ninja"
elif command -v ninja >/dev/null 2>&1; then
  NINJA_BIN="$(command -v ninja)"
fi
GENERATOR_ARGS=()
if [[ -n "${NINJA_BIN}" ]]; then
  GENERATOR_ARGS=(-G Ninja "-DCMAKE_MAKE_PROGRAM=${NINJA_BIN}")
fi

CARGO_BIN="$(command -v cargo || true)"
if [[ -z "${CARGO_BIN}" ]]; then
  echo "error: cargo not found in PATH" >&2
  exit 1
fi

if [[ "${SKIP_RUSTUP}" -eq 0 ]] && command -v rustup >/dev/null 2>&1; then
  if ! rustup target list --installed | grep -qx "${RUST_TARGET}"; then
    echo "==> Installing Rust target ${RUST_TARGET}"
    rustup target add "${RUST_TARGET}"
  fi
fi

# Export Cargo + cc-rs cross-compilation variables for the OHOS NDK clang wrapper.
export "CARGO_TARGET_${CARGO_ENV_TRIPLE}_LINKER=${CLANG_CC}"
export "CARGO_TARGET_${CARGO_ENV_TRIPLE}_AR=${LLVM_AR}"
export "CC_${CC_ENV_TRIPLE}=${CLANG_CC}"
export "CXX_${CC_ENV_TRIPLE}=${CLANG_CXX}"
export "AR_${CC_ENV_TRIPLE}=${LLVM_AR}"

echo "==> Building LMFlow static SDK for HarmonyOS (${ABI} / ${RUST_TARGET})"
echo "    REPO_ROOT  : ${REPO_ROOT}"
echo "    OHOS_NDK   : ${OHOS_NDK}"
echo "    BUILD_TYPE : ${BUILD_TYPE} (STL=${STL})"
echo "    OUT_DIR    : ${OUT_DIR}"

rm -rf "${BUILD_DIR}"
"${CMAKE_BIN}" -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
  "${GENERATOR_ARGS[@]}" \
  -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN_FILE}" \
  -DOHOS_ARCH="${ABI}" \
  -DOHOS_STL="${STL}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCARGO="${CARGO_BIN}" \
  -DLMFLOW_RUST_TARGET="${RUST_TARGET}" \
  -DLMFLOW_BUILD_SHARED_LIBS=OFF \
  -DLMFLOW_BUILD_TESTS=OFF \
  -DLMFLOW_BUILD_BENCHMARKS=OFF \
  -DLMFLOW_BUILD_PYTHON=OFF \
  -DLMFLOW_BUILD_CLI=OFF \
  -DLMFLOW_BUILD_FFMPEG_PLUGINS=OFF

"${CMAKE_BIN}" --build "${BUILD_DIR}" --parallel

rm -rf "${OUT_DIR}"
"${CMAKE_BIN}" --install "${BUILD_DIR}" --prefix "${OUT_DIR}"

echo "==> Installed HarmonyOS LMFlow SDK to ${OUT_DIR}:"
ls -lh "${OUT_DIR}/lib"
