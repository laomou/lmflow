#!/usr/bin/env bash
# Build LMFlow Apple XCFramework (CLmFlow.xcframework) covering:
#   - ios-arm64           (iPhoneOS 15.0+)
#   - ios-arm64-simulator (iPhoneSimulator 15.0+)
#   - macos-arm64         (macOS 13.0+)
#
# Each slice is a dynamic CLmFlow.framework force-loading liblmflow_core.a and
# liblmflow_kernels.a while exporting ONLY the pure C ABI (_lmflow_*). That
# preserves every built-in C++ kernel static constructor, keeps a single shared
# process-wide kernel/type registry across Swift and custom C++ kernels, and
# prevents C++ symbol collisions with companion SDKs.
#
# Usage:
#   ./scripts/build_apple_xcframework.sh [options]
#
# Options:
#   --version <ver>                Bundle/release version (default: from CMakeLists.txt)
#   --slices <csv>                 Comma-separated slices (default: ios-arm64,ios-arm64-simulator,macos-arm64)
#   --out-dir <dir>                Output directory (default: dist/apple)
#   --build-dir <dir>              Scratch build directory (default: build/apple-xcframework)
#   --ios-sdk-dir <dir>            Reuse prebuilt static ios-arm64 SDK prefix
#   --ios-sim-sdk-dir <dir>        Reuse prebuilt static ios-arm64-simulator SDK prefix
#   --macos-sdk-dir <dir>          Reuse prebuilt static macos-arm64 SDK prefix
#   --install-package-xcframework  Copy CLmFlow.xcframework into lmflow/apple/CLmFlow.xcframework
#   --skip-swift-test              Do not run swift test even if --install-package-xcframework is set
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION=""
SLICES="ios-arm64,ios-arm64-simulator,macos-arm64"
OUT_DIR="${ROOT_DIR}/dist/apple"
BUILD_DIR="${ROOT_DIR}/build/apple-xcframework"
IOS_SDK_DIR=""
IOS_SIM_SDK_DIR=""
MACOS_SDK_DIR=""
INSTALL_PACKAGE_XCFW=0
SKIP_SWIFT_TEST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --slices) SLICES="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --ios-sdk-dir) IOS_SDK_DIR="$2"; shift 2 ;;
    --ios-sim-sdk-dir) IOS_SIM_SDK_DIR="$2"; shift 2 ;;
    --macos-sdk-dir) MACOS_SDK_DIR="$2"; shift 2 ;;
    --install-package-xcframework) INSTALL_PACKAGE_XCFW=1; shift ;;
    --skip-swift-test) SKIP_SWIFT_TEST=1; shift ;;
    -h|--help)
      sed -n "2,26p" "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: build_apple_xcframework.sh must run on macOS (Xcode / xcodebuild required)." >&2
  exit 1
fi

CMAKE_VERSION="$(sed -nE 's/^project\(lmflow VERSION ([0-9]+\.[0-9]+\.[0-9]+).*/\1/p' "${ROOT_DIR}/CMakeLists.txt" | head -n1)"
CMAKE_VERSION="${CMAKE_VERSION:-0.10.0}"
if [[ -z "$VERSION" ]]; then
  VERSION="$CMAKE_VERSION"
fi
BUNDLE_VERSION="${VERSION#v}"
BUNDLE_VERSION="${BUNDLE_VERSION%%-*}"
if [[ ! "$BUNDLE_VERSION" =~ ^[0-9]+(\.[0-9]+){0,2}$ ]]; then
  BUNDLE_VERSION="$CMAKE_VERSION"
fi
ASSET_VERSION="${VERSION}"

mkdir -p "$OUT_DIR" "$BUILD_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
BUILD_DIR="$(cd "$BUILD_DIR" && pwd)"

echo "==> Building LMFlow Apple XCFramework (${ASSET_VERSION}, bundle ${BUNDLE_VERSION})"
echo "    slices: ${SLICES}"

RESOLVED_SDK_DIR=""

build_static_slice() {
  local slice="$1"
  local existing_dir="$2"
  local sdk_out="${BUILD_DIR}/sdk-${slice}"

  if [[ -n "$existing_dir" ]]; then
    echo "==> Reusing prebuilt ${slice} SDK: ${existing_dir}"
    RESOLVED_SDK_DIR="$existing_dir"
    return 0
  fi

  local bdir="${BUILD_DIR}/cmake-${slice}"
  rm -rf "$bdir" "$sdk_out"

  local rust_target=""
  local cmake_args=(
    -S "${ROOT_DIR}"
    -B "$bdir"
    -DCMAKE_BUILD_TYPE=Release
    -DLMFLOW_BUILD_SHARED_LIBS=OFF
    -DLMFLOW_BUILD_TESTS=OFF
    -DLMFLOW_BUILD_CLI=OFF
    -DLMFLOW_BUILD_PYTHON=OFF
    -DLMFLOW_BUILD_FFMPEG_PLUGINS=OFF
  )

  case "$slice" in
    ios-arm64)
      rust_target="aarch64-apple-ios"
      export IPHONEOS_DEPLOYMENT_TARGET=15.0
      cmake_args+=(
        -DCMAKE_SYSTEM_NAME=iOS
        -DCMAKE_OSX_SYSROOT=iphoneos
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0
        -DLMFLOW_RUST_TARGET="$rust_target"
      )
      ;;
    ios-arm64-simulator)
      rust_target="aarch64-apple-ios-sim"
      export IPHONEOS_DEPLOYMENT_TARGET=15.0
      cmake_args+=(
        -DCMAKE_SYSTEM_NAME=iOS
        -DCMAKE_OSX_SYSROOT=iphonesimulator
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0
        -DLMFLOW_RUST_TARGET="$rust_target"
      )
      ;;
    macos-arm64)
      rust_target="aarch64-apple-darwin"
      export MACOSX_DEPLOYMENT_TARGET=13.0
      cmake_args+=(
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0
        -DLMFLOW_RUST_TARGET="$rust_target"
      )
      ;;
    *)
      echo "ERROR: unsupported slice ${slice}" >&2
      exit 2
      ;;
  esac

  if command -v rustup >/dev/null 2>&1; then
    if ! rustup target list --installed | grep -qx "$rust_target"; then
      echo "ERROR: Rust target '${rust_target}' is not installed. Run: rustup target add ${rust_target}" >&2
      exit 1
    fi
  fi

  echo "==> Configuring & building static SDK for ${slice}..."
  cmake "${cmake_args[@]}"
  cmake --build "$bdir" --config Release --parallel
  cmake --install "$bdir" --config Release --prefix "$sdk_out"
  RESOLVED_SDK_DIR="$sdk_out"
}

write_info_plist() {
  local plist_path="$1"
  local platform_name="$2"
  local min_key="$3"
  local min_ver="$4"
  cat > "$plist_path" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleExecutable</key>
	<string>CLmFlow</string>
	<key>CFBundleIdentifier</key>
	<string>io.github.lmflow-ai.CLmFlow</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>CLmFlow</string>
	<key>CFBundlePackageType</key>
	<string>FMWK</string>
	<key>CFBundleShortVersionString</key>
	<string>${BUNDLE_VERSION}</string>
	<key>CFBundleVersion</key>
	<string>${BUNDLE_VERSION}</string>
	<key>${min_key}</key>
	<string>${min_ver}</string>
	<key>CFBundleSupportedPlatforms</key>
	<array>
		<string>${platform_name}</string>
	</array>
</dict>
</plist>
EOF
}

write_headers_and_modulemap() {
  local headers_dir="$1"
  local modules_dir="$2"
  local sdk_dir="$3"

  mkdir -p "$headers_dir" "$modules_dir"
  cp "${sdk_dir}/include/lmflow/"*.h "${headers_dir}/"
  cp "${sdk_dir}/include/lmflow/"*.hpp "${headers_dir}/"

  cat > "${headers_dir}/CLmFlow.h" <<'EOF'
#ifndef CLMFLOW_UMBRELLA_H
#define CLMFLOW_UMBRELLA_H

#include "flow.h"
#include "gpu_buffer.h"

#endif /* CLMFLOW_UMBRELLA_H */
EOF

  cat > "${modules_dir}/module.modulemap" <<'EOF'
framework module CLmFlow {
  header "CLmFlow.h"
  export *
}
EOF
}

assemble_framework_slice() {
  local slice="$1"
  local sdk_dir="$2"
  local fw_root="${BUILD_DIR}/frameworks/${slice}/CLmFlow.framework"
  rm -rf "$fw_root"

  local core_a="${sdk_dir}/lib/liblmflow_core.a"
  local kernels_a="${sdk_dir}/lib/liblmflow_kernels.a"
  if [[ ! -f "$core_a" || ! -f "$kernels_a" ]]; then
    echo "ERROR: Missing liblmflow_core.a or liblmflow_kernels.a in ${sdk_dir}/lib" >&2
    exit 1
  fi

  local xc_sdk="" clang_target="" install_name="" bin_path=""
  local headers_dir="" modules_dir="" plist_path="" privacy_path=""
  local platform_name="" min_key="" min_ver=""

  case "$slice" in
    ios-arm64)
      xc_sdk="iphoneos"
      clang_target="arm64-apple-ios15.0"
      install_name="@rpath/CLmFlow.framework/CLmFlow"
      bin_path="${fw_root}/CLmFlow"
      headers_dir="${fw_root}/Headers"
      modules_dir="${fw_root}/Modules"
      plist_path="${fw_root}/Info.plist"
      privacy_path="${fw_root}/PrivacyInfo.xcprivacy"
      platform_name="iPhoneOS"
      min_key="MinimumOSVersion"
      min_ver="15.0"
      mkdir -p "$fw_root"
      ;;
    ios-arm64-simulator)
      xc_sdk="iphonesimulator"
      clang_target="arm64-apple-ios15.0-simulator"
      install_name="@rpath/CLmFlow.framework/CLmFlow"
      bin_path="${fw_root}/CLmFlow"
      headers_dir="${fw_root}/Headers"
      modules_dir="${fw_root}/Modules"
      plist_path="${fw_root}/Info.plist"
      privacy_path="${fw_root}/PrivacyInfo.xcprivacy"
      platform_name="iPhoneSimulator"
      min_key="MinimumOSVersion"
      min_ver="15.0"
      mkdir -p "$fw_root"
      ;;
    macos-arm64)
      xc_sdk="macosx"
      clang_target="arm64-apple-macos13.0"
      install_name="@rpath/CLmFlow.framework/Versions/A/CLmFlow"
      bin_path="${fw_root}/Versions/A/CLmFlow"
      headers_dir="${fw_root}/Versions/A/Headers"
      modules_dir="${fw_root}/Versions/A/Modules"
      plist_path="${fw_root}/Versions/A/Resources/Info.plist"
      privacy_path="${fw_root}/Versions/A/Resources/PrivacyInfo.xcprivacy"
      platform_name="MacOSX"
      min_key="LSMinimumSystemVersion"
      min_ver="13.0"
      mkdir -p "${fw_root}/Versions/A/Resources"
      ln -sfn "A" "${fw_root}/Versions/Current"
      ln -sfn "Versions/Current/CLmFlow" "${fw_root}/CLmFlow"
      ln -sfn "Versions/Current/Headers" "${fw_root}/Headers"
      ln -sfn "Versions/Current/Modules" "${fw_root}/Modules"
      ln -sfn "Versions/Current/Resources" "${fw_root}/Resources"
      ;;
  esac

  local sysroot
  sysroot="$(xcrun --sdk "$xc_sdk" --show-sdk-path)"

  local exports_file="${BUILD_DIR}/lmflow_exports.txt"
  printf '_lmflow_*\n' > "$exports_file"

  echo "==> Linking dynamic CLmFlow.framework for ${slice} (${clang_target})..."
  xcrun --sdk "$xc_sdk" clang++ \
    -dynamiclib \
    -target "$clang_target" \
    -isysroot "$sysroot" \
    -install_name "$install_name" \
    -compatibility_version 6.0.0 \
    -current_version "$BUNDLE_VERSION" \
    -Wl,-force_load,"$core_a" \
    -Wl,-force_load,"$kernels_a" \
    -Wl,-exported_symbols_list,"$exports_file" \
    -o "$bin_path"

  xcrun strip -x "$bin_path"

  local exported
  exported="$(nm -gU "$bin_path" | awk 'NF >= 3 {print $3}')"
  for required_sym in     _lmflow_abi_version     _lmflow_graph_init_from_yaml     _lmflow_graph_update_node_options     _lmflow_graph_update_node_options_ex     _lmflow_graph_node_options_json     _lmflow_load_plugin     _lmflow_load_plugin_ex     _lmflow_verify_plugin; do
    echo "$exported" | grep -q "^${required_sym}$" || { echo "ERROR: ${required_sym} missing in ${slice}" >&2; exit 1; }
  done
  if echo "$exported" | grep -qv '^_lmflow_'; then
    echo "ERROR: Unexpected non-lmflow exported symbols in ${slice}:" >&2
    echo "$exported" | grep -v '^_lmflow_' | head -n 20 >&2
    exit 1
  fi
  echo "    [${slice}] exported C ABI symbols: $(echo "$exported" | wc -l | tr -d ' ')"

  local deps
  deps="$(otool -L "$bin_path" | tail -n +2 | awk '{print $1}')"
  if echo "$deps" | grep -qvE '^(@rpath/CLmFlow\.framework/|/usr/lib/|/System/Library/)'; then
    echo "ERROR: Unexpected non-system dependency in ${slice}:" >&2
    echo "$deps" >&2
    exit 1
  fi

  write_headers_and_modulemap "$headers_dir" "$modules_dir" "$sdk_dir"
  write_info_plist "$plist_path" "$platform_name" "$min_key" "$min_ver"
  cp "${ROOT_DIR}/lmflow/apple/PrivacyInfo.xcprivacy" "$privacy_path"
  codesign --force --sign - --timestamp=none "$fw_root"
}

XCFW_ARGS=()
IFS=',' read -ra SLICE_LIST <<< "$SLICES"
for slice in "${SLICE_LIST[@]}"; do
  existing=""
  case "$slice" in
    ios-arm64) existing="$IOS_SDK_DIR" ;;
    ios-arm64-simulator) existing="$IOS_SIM_SDK_DIR" ;;
    macos-arm64) existing="$MACOS_SDK_DIR" ;;
  esac
  build_static_slice "$slice" "$existing"
  assemble_framework_slice "$slice" "$RESOLVED_SDK_DIR"
  XCFW_ARGS+=(-framework "${BUILD_DIR}/frameworks/${slice}/CLmFlow.framework")
done

XCFW_PATH="${OUT_DIR}/CLmFlow.xcframework"
rm -rf "$XCFW_PATH"
echo "==> Assembling ${XCFW_PATH}..."
xcodebuild -create-xcframework "${XCFW_ARGS[@]}" -output "$XCFW_PATH"

ZIP_NAME="CLmFlow-${ASSET_VERSION}.xcframework.zip"
ZIP_PATH="${OUT_DIR}/${ZIP_NAME}"
rm -f "$ZIP_PATH" "${ZIP_PATH}.sha256"
echo "==> Archiving ${ZIP_PATH} (preserving macOS framework symlinks)..."
ditto -c -k --sequesterRsrc --keepParent "$XCFW_PATH" "$ZIP_PATH"

if command -v swift >/dev/null 2>&1; then
  CHECKSUM="$(cd "${ROOT_DIR}/lmflow/apple" && swift package compute-checksum "$ZIP_PATH")"
else
  CHECKSUM="$(shasum -a 256 "$ZIP_PATH" | awk '{print $1}')"
fi
echo "${CHECKSUM}  ${ZIP_NAME}" > "${ZIP_PATH}.sha256"
echo "==> SwiftPM checksum: ${CHECKSUM}"

SPM_STAGE="${BUILD_DIR}/lmflow-${ASSET_VERSION}-apple-swiftpm"
rm -rf "$SPM_STAGE"
mkdir -p "$SPM_STAGE"
cp -R "${ROOT_DIR}/lmflow/apple/Sources" "$SPM_STAGE/Sources"
cp -R "${ROOT_DIR}/lmflow/apple/Tests" "$SPM_STAGE/Tests"
cp "${ROOT_DIR}/lmflow/apple/README.md" "$SPM_STAGE/README.md"
cp "${ROOT_DIR}/LICENSE" "$SPM_STAGE/LICENSE"
cat > "${SPM_STAGE}/Package.swift" <<EOF
// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "LmFlow",
    platforms: [
        .iOS(.v15),
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "LmFlow",
            targets: ["LmFlow"]
        ),
    ],
    targets: [
        .binaryTarget(
            name: "CLmFlow",
            url: "https://github.com/lmflow-ai/lmflow/releases/download/${ASSET_VERSION}/${ZIP_NAME}",
            checksum: "${CHECKSUM}"
        ),
        .target(
            name: "LmFlow",
            dependencies: ["CLmFlow"],
            path: "Sources/LmFlow"
        ),
        .testTarget(
            name: "LmFlowTests",
            dependencies: ["LmFlow"],
            path: "Tests/LmFlowTests"
        ),
    ]
)
EOF
SPM_ZIP="${OUT_DIR}/lmflow-${ASSET_VERSION}-apple-swiftpm.zip"
rm -f "$SPM_ZIP"
ditto -c -k --sequesterRsrc --keepParent "$SPM_STAGE" "$SPM_ZIP"

if [[ "$INSTALL_PACKAGE_XCFW" -eq 1 ]]; then
  rm -rf "${ROOT_DIR}/lmflow/apple/CLmFlow.xcframework"
  cp -R "$XCFW_PATH" "${ROOT_DIR}/lmflow/apple/CLmFlow.xcframework"
  echo "==> Installed ${ROOT_DIR}/lmflow/apple/CLmFlow.xcframework"
  if [[ "$SKIP_SWIFT_TEST" -eq 0 ]]; then
    echo "==> Running swift test --package-path lmflow/apple..."
    swift test --package-path "${ROOT_DIR}/lmflow/apple"
    SIM_SLICE="$(find "${ROOT_DIR}/lmflow/apple/CLmFlow.xcframework" -maxdepth 1 -type d -name 'ios-*simulator' | head -n1)"
    if [[ -n "$SIM_SLICE" ]]; then
      echo "==> Verifying Swift module compilation against $(basename "$SIM_SLICE") slice..."
      xcrun --sdk iphonesimulator swiftc \
        -sdk "$(xcrun --sdk iphonesimulator --show-sdk-path)" \
        -target arm64-apple-ios15.0-simulator \
        -F "$SIM_SLICE" \
        -parse-as-library -emit-module -module-name LmFlow \
        "${ROOT_DIR}/lmflow/apple/Sources/LmFlow/"*.swift \
        -o "${BUILD_DIR}/LmFlow-iossim.swiftmodule"
    fi
    IOS_SLICE="${ROOT_DIR}/lmflow/apple/CLmFlow.xcframework/ios-arm64"
    if [[ -d "$IOS_SLICE" ]]; then
      echo "==> Verifying Swift module compilation against ios-arm64 slice..."
      xcrun --sdk iphoneos swiftc \
        -sdk "$(xcrun --sdk iphoneos --show-sdk-path)" \
        -target arm64-apple-ios15.0 \
        -F "$IOS_SLICE" \
        -parse-as-library -emit-module -module-name LmFlow \
        "${ROOT_DIR}/lmflow/apple/Sources/LmFlow/"*.swift \
        -o "${BUILD_DIR}/LmFlow-ios.swiftmodule"
    fi
  fi
fi

echo "==> Apple XCFramework artifacts:"
ls -lh "$ZIP_PATH" "${ZIP_PATH}.sha256" "$SPM_ZIP"
