#!/usr/bin/env bash
# Build the official LMFlow Android Prefab AAR and Maven repository bundle.
#
# Outputs under OUT_DIR (default: <repo>/dist/android):
#   - lmflow-android-v<VERSION>.aar
#   - lmflow-android-v<VERSION>-maven.zip  (Maven repository layout for 1-line Gradle use)
#   - maven-repo/                          (Unpacked local Maven repository)
#
# Usage:
#   ./scripts/build_android_aar.sh [--version 0.10.0] [--sdk-dir /path/to/android-arm64] [--out-dir dist/android]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION=""
SDK_DIR=""
OUT_DIR="${REPO_ROOT}/dist/android"
API_LEVEL="${LMFLOW_ANDROID_API_LEVEL:-24}"
NDK_VERSION="${LMFLOW_ANDROID_NDK_VERSION:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --sdk-dir) SDK_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --api-level) API_LEVEL="$2"; shift 2 ;;
    --ndk-version) NDK_VERSION="$2"; shift 2 ;;
    -h|--help)
      sed -n "2,12p" "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${VERSION}" ]]; then
  VERSION="$(sed -nE "s/^project\(lmflow VERSION ([0-9]+\.[0-9]+\.[0-9]+[^ )]*).*/\1/p" "${REPO_ROOT}/CMakeLists.txt" | head -n1)"
  VERSION="${VERSION:-0.10.0}"
fi
VERSION="${VERSION#v}"

SDK_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
NDK_HOME="${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-${ANDROID_NDK_ROOT:-}}}"
if [[ -z "${NDK_HOME}" && -n "${SDK_HOME}" && -d "${SDK_HOME}/ndk" ]]; then
  NDK_HOME="$(ls -1d "${SDK_HOME}/ndk/"* 2>/dev/null | sort -V | tail -n1 || true)"
fi
if [[ -z "${NDK_HOME}" || ! -d "${NDK_HOME}" ]]; then
  echo "ERROR: ANDROID_NDK_HOME / ANDROID_NDK_LATEST_HOME (or ANDROID_HOME/ndk/*) is not set or does not exist." >&2
  exit 1
fi
if [[ -z "${NDK_VERSION}" ]]; then
  NDK_VERSION="$(basename "${NDK_HOME}")"
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

# 1. Build the static android-arm64 LMFlow SDK unless an existing --sdk-dir was supplied.
if [[ -z "${SDK_DIR}" ]]; then
  SDK_DIR="${REPO_ROOT}/lmflow/android/.sdk/android-arm64"
  BUILD_DIR="${REPO_ROOT}/build-android-aar-sdk"
  HOST_TAG="$(uname -s | tr "[:upper:]" "[:lower:]")-$(uname -m)"
  case "${HOST_TAG}" in
    linux-x86_64) NDK_HOST="linux-x86_64" ;;
    darwin-arm64|darwin-x86_64) NDK_HOST="darwin-x86_64" ;;
    *) NDK_HOST="${HOST_TAG}" ;;
  esac
  TOOLCHAIN_BIN="${NDK_HOME}/toolchains/llvm/prebuilt/${NDK_HOST}/bin"
  export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${TOOLCHAIN_BIN}/aarch64-linux-android${API_LEVEL}-clang"
  export CC_aarch64_linux_android="${TOOLCHAIN_BIN}/aarch64-linux-android${API_LEVEL}-clang"
  export CXX_aarch64_linux_android="${TOOLCHAIN_BIN}/aarch64-linux-android${API_LEVEL}-clang++"
  export AR_aarch64_linux_android="${TOOLCHAIN_BIN}/llvm-ar"

  echo "==> Building static android-arm64 LMFlow SDK (API ${API_LEVEL}) into ${SDK_DIR}"
  cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="${NDK_HOME}/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM="android-${API_LEVEL}" \
    -DANDROID_STL=c++_static \
    -DLMFLOW_RUST_TARGET=aarch64-linux-android \
    -DLMFLOW_BUILD_SHARED_LIBS=OFF \
    -DLMFLOW_BUILD_CLI=OFF \
    -DLMFLOW_BUILD_PYTHON=OFF \
    -DLMFLOW_BUILD_TESTS=OFF \
    -DCMAKE_INSTALL_PREFIX="${SDK_DIR}"
  cmake --build "${BUILD_DIR}" --target lmflow_kernels_archive
  rm -rf "${SDK_DIR}"
  cmake --install "${BUILD_DIR}"
fi

SDK_DIR="$(cd "${SDK_DIR}" && pwd)"
echo "==> Building LMFlow Android Prefab AAR v${VERSION} using SDK ${SDK_DIR}"

GRADLE_ARGS=(
  ":lmflow-android:assembleRelease"
  ":lmflow-android:publishReleasePublicationToLocalStagingRepository"
  "-PlmflowVersion=${VERSION}"
  "-PlmflowAndroidSdkDir=${SDK_DIR}"
  "--no-daemon"
)
if [[ -n "${NDK_VERSION}" && -n "${SDK_HOME}" && -d "${SDK_HOME}/ndk/${NDK_VERSION}" ]]; then
  GRADLE_ARGS+=("-PlmflowNdkVersion=${NDK_VERSION}")
fi

(cd "${REPO_ROOT}/lmflow/android" && ./gradlew "${GRADLE_ARGS[@]}")

AAR_SRC="${REPO_ROOT}/lmflow/android/lmflow-android/build/outputs/aar/lmflow-android-release.aar"
MAVEN_SRC="${REPO_ROOT}/lmflow/android/lmflow-android/build/maven-repo"
if [[ ! -f "${AAR_SRC}" ]]; then
  echo "ERROR: Expected AAR not found at ${AAR_SRC}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
AAR_DST="${OUT_DIR}/lmflow-android-v${VERSION}.aar"
MAVEN_DST="${OUT_DIR}/maven-repo"
MAVEN_ZIP="${OUT_DIR}/lmflow-android-v${VERSION}-maven.zip"

cp "${AAR_SRC}" "${AAR_DST}"
rm -rf "${MAVEN_DST}" "${MAVEN_ZIP}"
cp -R "${MAVEN_SRC}" "${MAVEN_DST}"
(cd "${MAVEN_DST}" && zip -qr "${MAVEN_ZIP}" .)

# Verify Prefab & ELF invariants inside the built AAR.
HOST_OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
READELF=""
for cand in "${NDK_HOME}/toolchains/llvm/prebuilt/${HOST_OS}-x86_64/bin/llvm-readelf" "${NDK_HOME}/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-readelf"; do
  if [[ -x "${cand}" ]]; then READELF="${cand}"; break; fi
done
python3 - "${AAR_DST}" "${READELF}" <<'PY'
import json, os, re, subprocess, sys, tempfile, zipfile
aar, readelf = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(aar) as z:
    names = set(z.namelist())
    required = [
        "classes.jar",
        "jni/arm64-v8a/liblmflow.so",
        "jni/arm64-v8a/liblmflow_jni.so",
        "prefab/prefab.json",
        "prefab/modules/lmflow/module.json",
        "prefab/modules/lmflow/libs/android.arm64-v8a/abi.json",
        "prefab/modules/lmflow/libs/android.arm64-v8a/liblmflow.so",
        "prefab/modules/lmflow/include/lmflow/flow.h",
        "prefab/modules/lmflow/include/lmflow/flow.hpp",
        "prefab/modules/lmflow/include/lmflow/gpu_buffer.h",
        "prefab/modules/lmflow/include/lmflow/gpu_buffer.hpp",
    ]
    missing = [r for r in required if r not in names]
    if missing:
        raise SystemExit(f"AAR missing required entries: {missing}")
    abi = json.loads(z.read("prefab/modules/lmflow/libs/android.arm64-v8a/abi.json"))
    if abi.get("stl") != "none":
        raise SystemExit(f"Expected Prefab stl=none for pure C-ABI liblmflow.so, got: {abi}")

    if readelf and os.path.exists(readelf):
        with tempfile.TemporaryDirectory() as td:
            for rel, is_core in [("jni/arm64-v8a/liblmflow.so", True), ("jni/arm64-v8a/liblmflow_jni.so", False)]:
                so = os.path.join(td, os.path.basename(rel))
                with open(so, "wb") as f:
                    f.write(z.read(rel))
                # 16KB page-size alignment check (Android 15+ Play requirement)
                phdrs = subprocess.check_output([readelf, "-lW", so], text=True)
                loads = [l for l in phdrs.splitlines() if l.strip().startswith("LOAD")]
                if not loads:
                    raise SystemExit(f"{rel}: no PT_LOAD segments found")
                for line in loads:
                    align = line.split()[-1]
                    if int(align, 16) < 0x4000:
                        raise SystemExit(f"{rel}: PT_LOAD alignment {align} < 0x4000 (16KB): {line}")
                # DT_NEEDED check
                dyn = subprocess.check_output([readelf, "-dW", so], text=True)
                needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", dyn)
                allowed = {"libdl.so", "libm.so", "libc.so"} if is_core else {"liblmflow.so", "liblog.so", "libdl.so", "libm.so", "libc.so"}
                extra = [n for n in needed if n not in allowed]
                if extra:
                    raise SystemExit(f"{rel}: unexpected DT_NEEDED {extra} (all={needed})")
                # Exported dynamic symbol hygiene on liblmflow.so
                if is_core:
                    syms_out = subprocess.check_output([readelf, "--dyn-syms", "-W", so], text=True)
                    exported = []
                    for line in syms_out.splitlines():
                        parts = line.split()
                        if len(parts) >= 8 and parts[4] in ("GLOBAL", "WEAK") and parts[5] == "DEFAULT" and parts[6] != "UND":
                            exported.append(parts[7].split("@")[0])
                    required_syms = (
                        "lmflow_abi_version",
                        "lmflow_graph_init_from_yaml",
                        "lmflow_graph_update_node_options",
                        "lmflow_graph_update_node_options_ex",
                        "lmflow_graph_node_options_json",
                        "lmflow_load_plugin",
                        "lmflow_load_plugin_ex",
                        "lmflow_verify_plugin",
                    )
                    missing_syms = [s for s in required_syms if s not in exported]
                    if missing_syms:
                        raise SystemExit(f"{rel}: missing core C ABI exports {missing_syms} (found {len(exported)})")
                    leaked = [s for s in exported if not s.startswith("lmflow_")]
                    if leaked:
                        raise SystemExit(f"{rel}: leaked non-lmflow symbols: {leaked[:15]}")
                    print(f"Verified ELF {rel}: NEEDED={needed}, {len(exported)} pure lmflow_* exports, 16KB PT_LOAD aligned")
                else:
                    print(f"Verified ELF {rel}: NEEDED={needed}, 16KB PT_LOAD aligned")

    print(f"Verified AAR {aar}: {len(names)} entries, Prefab abi.json={abi}")
PY

echo "==> Built Android Prefab AAR artifacts:"
ls -lh "${AAR_DST}" "${MAVEN_ZIP}"
