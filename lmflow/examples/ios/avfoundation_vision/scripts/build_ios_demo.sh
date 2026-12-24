#!/usr/bin/env bash
set -euo pipefail

# Build helper for the iOS AVFoundation + CoreVideo LMFlow Vision demo.
#
# Usage:
#   ./scripts/build_ios_demo.sh [--skip-xcframework] [--device | --simulator] [--open]
#
# On macOS with Xcode 15+ and XcodeGen:
#   1. Ensures lmflow/apple/CLmFlow.xcframework exists (builds it via scripts/build_apple_xcframework.sh
#      unless --skip-xcframework is passed or it already exists).
#   2. Generates LmFlowVisionDemo.xcodeproj via xcodegen.
#   3. Builds the iOS Simulator (default, unsigned) or iOS Device target via xcodebuild.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${DEMO_DIR}/../../../.." && pwd)"
XCFRAMEWORK_PATH="${REPO_ROOT}/lmflow/apple/CLmFlow.xcframework"

SKIP_XCFRAMEWORK=0
TARGET_MODE="simulator"
OPEN_XCODE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-xcframework) SKIP_XCFRAMEWORK=1; shift ;;
    --device) TARGET_MODE="device"; shift ;;
    --simulator) TARGET_MODE="simulator"; shift ;;
    --open) OPEN_XCODE=1; shift ;;
    -h|--help)
      sed -n '3,14p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script builds the iOS Xcode app on macOS. On Linux, build & run Core/native_bench instead:" >&2
  echo "  cmake -S "${DEMO_DIR}/Core" -B /tmp/ios-vision-bench -DCMAKE_PREFIX_PATH=<lmflow-sdk-prefix>" >&2
  echo "  cmake --build /tmp/ios-vision-bench && /tmp/ios-vision-bench/lmflow_ios_vision_bench "${DEMO_DIR}/Resources/vision_pipeline.yaml"" >&2
  exit 1
fi

if [[ "${SKIP_XCFRAMEWORK}" -eq 0 && ! -d "${XCFRAMEWORK_PATH}" ]]; then
  echo "==> Building CLmFlow.xcframework..."
  "${REPO_ROOT}/scripts/build_apple_xcframework.sh" --install-package-xcframework
fi

if ! command -v xcodegen >/dev/null 2>&1; then
  echo "ERROR: xcodegen not found. Install with: brew install xcodegen" >&2
  exit 1
fi

echo "==> Generating LmFlowVisionDemo.xcodeproj..."
(cd "${DEMO_DIR}" && xcodegen generate)

if [[ "${OPEN_XCODE}" -eq 1 ]]; then
  open "${DEMO_DIR}/LmFlowVisionDemo.xcodeproj"
  exit 0
fi

if [[ "${TARGET_MODE}" == "simulator" ]]; then
  echo "==> Building LmFlowVisionDemo for iOS Simulator (arm64, unsigned)..."
  xcodebuild \
    -project "${DEMO_DIR}/LmFlowVisionDemo.xcodeproj" \
    -scheme LmFlowVisionDemo \
    -configuration Debug \
    -destination 'generic/platform=iOS Simulator' \
    CODE_SIGNING_ALLOWED=NO \
    build
else
  echo "==> Building LmFlowVisionDemo for physical iOS Device (arm64)..."
  echo "    (Open LmFlowVisionDemo.xcodeproj in Xcode to choose your Development Team for signing.)"
  xcodebuild \
    -project "${DEMO_DIR}/LmFlowVisionDemo.xcodeproj" \
    -scheme LmFlowVisionDemo \
    -configuration Release \
    -destination 'generic/platform=iOS' \
    CODE_SIGNING_ALLOWED=NO \
    build
fi
