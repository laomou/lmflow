#!/usr/bin/env bash
# Generate a standalone SwiftPM package repository layout pinned to a GitHub Release
# CLmFlow-<tag>.xcframework.zip + SHA-256 checksum (suitable for lmflow-ai/lmflow-apple).
#
# Usage:
#   ./scripts/sync_swiftpm_package.sh --version v0.10.0 --checksum <sha256> --out-dir /path/to/lmflow-apple
#   ./scripts/sync_swiftpm_package.sh --version v0.10.0 --checksums-file SHA256SUMS.txt --out-dir /path/to/lmflow-apple
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION=""
CHECKSUM=""
CHECKSUMS_FILE=""
OUT_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --checksum) CHECKSUM="$2"; shift 2 ;;
    --checksums-file) CHECKSUMS_FILE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$VERSION" || -z "$OUT_DIR" ]]; then
  echo "Usage: $0 --version <vX.Y.Z> (--checksum <sha256> | --checksums-file <SHA256SUMS.txt>) --out-dir <dir>" >&2
  exit 2
fi

[[ "$VERSION" == v* ]] || VERSION="v${VERSION}"
ZIP_NAME="CLmFlow-${VERSION}.xcframework.zip"

if [[ -z "$CHECKSUM" && -n "$CHECKSUMS_FILE" ]]; then
  CHECKSUM="$(awk -v f="$ZIP_NAME" '$2 == f || $2 == ("*" f) { print $1; exit }' "$CHECKSUMS_FILE")"
fi
if [[ ! "$CHECKSUM" =~ ^[0-9a-fA-F]{64}$ ]]; then
  echo "ERROR: invalid or missing 64-hex SHA-256 checksum for ${ZIP_NAME}: '${CHECKSUM}'" >&2
  exit 1
fi
CHECKSUM="$(printf '%s' "$CHECKSUM" | tr '[:upper:]' '[:lower:]')"

mkdir -p "$OUT_DIR"
rm -rf "$OUT_DIR/Sources" "$OUT_DIR/Tests"
cp -R "$REPO_ROOT/lmflow/apple/Sources" "$OUT_DIR/Sources"
cp -R "$REPO_ROOT/lmflow/apple/Tests" "$OUT_DIR/Tests"
cp "$REPO_ROOT/lmflow/apple/README.md" "$OUT_DIR/README.md"
cp "$REPO_ROOT/LICENSE" "$OUT_DIR/LICENSE"

cat > "$OUT_DIR/Package.swift" <<EOF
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
            url: "https://github.com/lmflow-ai/lmflow/releases/download/${VERSION}/${ZIP_NAME}",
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

echo "==> Synced SwiftPM release package (${VERSION}) into ${OUT_DIR}"
echo "    binaryTarget: ${ZIP_NAME} (${CHECKSUM})"
