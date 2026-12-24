#!/bin/sh
# Official one-line installer for the LMFlow native CLI and C/C++ SDK.
#
# Usage:
#   curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh
#   curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh -s -- --with-ffmpeg
#   curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh -s -- --version v0.10.0 --prefix "$HOME/.lmflow"
#
# Environment variables (overridden by flags):
#   LMFLOW_VERSION            Release tag (default: latest)
#   LMFLOW_WITH_FFMPEG        Set to 1 to install the FFmpeg plugin variant
#   LMFLOW_PREFIX             Install root (default: $HOME/.lmflow)
#   LMFLOW_DOWNLOAD_BASE_URL  Override release download base URL (mirrors / offline testing)
#   LMFLOW_SKIP_VERIFY        Set to 1 to skip SHA256SUMS.txt verification (not recommended)
set -eu

REPO="lmflow-ai/lmflow"
VERSION="${LMFLOW_VERSION:-latest}"
WITH_FFMPEG="${LMFLOW_WITH_FFMPEG:-0}"
PREFIX="${LMFLOW_PREFIX:-$HOME/.lmflow}"
BASE_URL="${LMFLOW_DOWNLOAD_BASE_URL:-}"
SKIP_VERIFY="${LMFLOW_SKIP_VERIFY:-0}"

usage() {
  cat <<'EOF'
LMFlow installer (Linux x86_64 / aarch64, macOS arm64)

Options:
  --version <tag>     Release tag to install (e.g. v0.10.0) or "latest" (default)
  --with-ffmpeg       Install the FFmpeg media plugin variant (requires system FFmpeg 7.x)
  --prefix <dir>      Installation root directory (default: $HOME/.lmflow)
  --base-url <url>    Override download directory URL (e.g. mirror or file:///path)
  --skip-verify       Skip SHA-256 verification against SHA256SUMS.txt
  -h, --help          Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || { echo "error: --version requires a value" >&2; exit 2; }
      VERSION="$2"
      shift 2
      ;;
    --with-ffmpeg)
      WITH_FFMPEG=1
      shift
      ;;
    --prefix)
      [ "$#" -ge 2 ] || { echo "error: --prefix requires a value" >&2; exit 2; }
      PREFIX="$2"
      shift 2
      ;;
    --base-url)
      [ "$#" -ge 2 ] || { echo "error: --base-url requires a value" >&2; exit 2; }
      BASE_URL="$2"
      shift 2
      ;;
    --skip-verify)
      SKIP_VERIFY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command '$1' not found in PATH" >&2
    exit 1
  fi
}

need_cmd tar
if command -v curl >/dev/null 2>&1; then
  DOWNLOADER="curl"
elif command -v wget >/dev/null 2>&1; then
  DOWNLOADER="wget"
else
  echo "error: either 'curl' or 'wget' is required" >&2
  exit 1
fi

download_file() {
  url="$1"
  dest="$2"
  if [ "$DOWNLOADER" = "curl" ]; then
    curl -fsSL "$url" -o "$dest"
  else
    wget -qO "$dest" "$url"
  fi
}

compute_sha256() {
  file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print $1}'
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 "$file" | awk '{print $NF}'
  else
    echo "error: no SHA-256 tool found (need sha256sum, shasum, or openssl)" >&2
    exit 1
  fi
}

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Linux)
    case "$ARCH" in
      x86_64|amd64) TARGET="linux-x86_64" ;;
      aarch64|arm64) TARGET="linux-aarch64" ;;
      *)
        echo "error: unsupported Linux architecture '$ARCH' (supported: x86_64, aarch64)" >&2
        exit 1
        ;;
    esac
    ;;
  Darwin)
    case "$ARCH" in
      arm64|aarch64) TARGET="macos-arm64" ;;
      *)
        echo "error: unsupported macOS architecture '$ARCH' (supported: arm64 / Apple Silicon)" >&2
        exit 1
        ;;
    esac
    ;;
  *)
    echo "error: unsupported OS '$OS'. On Windows, use install.ps1 instead." >&2
    exit 1
    ;;
esac

if [ "$WITH_FFMPEG" = "1" ]; then
  TARGET="${TARGET}-ffmpeg"
fi

TMP_DIR="$(mktemp -d 2>/dev/null || mktemp -d -t lmflow-install)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

if [ "$VERSION" = "latest" ]; then
  if [ -n "$BASE_URL" ]; then
    echo "error: --version <tag> is required when using --base-url" >&2
    exit 2
  fi
  echo "==> Resolving latest LMFlow release..."
  RELEASE_JSON="$TMP_DIR/release.json"
  download_file "https://api.github.com/repos/${REPO}/releases/latest" "$RELEASE_JSON"
  VERSION="$(sed -nE 's/.*"tag_name"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/p' "$RELEASE_JSON" | head -n 1)"
  if [ -z "$VERSION" ]; then
    echo "error: could not determine latest release tag from GitHub API" >&2
    exit 1
  fi
fi

case "$VERSION" in
  v*) ;;
  *) VERSION="v${VERSION}" ;;
esac

ARCHIVE="lmflow-${VERSION}-${TARGET}.tar.gz"
if [ -n "$BASE_URL" ]; then
  BASE_URL="${BASE_URL%/}"
  ARCHIVE_URL="${BASE_URL}/${ARCHIVE}"
  SUMS_URL="${BASE_URL}/SHA256SUMS.txt"
else
  ARCHIVE_URL="https://github.com/${REPO}/releases/download/${VERSION}/${ARCHIVE}"
  SUMS_URL="https://github.com/${REPO}/releases/download/${VERSION}/SHA256SUMS.txt"
fi

ARCHIVE_PATH="$TMP_DIR/${ARCHIVE}"
echo "==> Downloading ${ARCHIVE}..."
download_file "$ARCHIVE_URL" "$ARCHIVE_PATH"

if [ "$SKIP_VERIFY" != "1" ]; then
  SUMS_PATH="$TMP_DIR/SHA256SUMS.txt"
  echo "==> Verifying SHA-256 checksum..."
  download_file "$SUMS_URL" "$SUMS_PATH"
  EXPECTED="$(awk -v f="$ARCHIVE" '$2 == f || $2 == ("*" f) { print $1; exit }' "$SUMS_PATH")"
  if [ -z "$EXPECTED" ]; then
    echo "error: ${ARCHIVE} not found in SHA256SUMS.txt" >&2
    exit 1
  fi
  ACTUAL="$(compute_sha256 "$ARCHIVE_PATH")"
  if [ "$ACTUAL" != "$EXPECTED" ]; then
    echo "error: SHA-256 mismatch for ${ARCHIVE}" >&2
    echo "  expected: ${EXPECTED}" >&2
    echo "  actual:   ${ACTUAL}" >&2
    exit 1
  fi
  echo "    SHA-256 verified: ${ACTUAL}"
fi

STAGE_DIR="$TMP_DIR/extract"
mkdir -p "$STAGE_DIR"
tar xzf "$ARCHIVE_PATH" -C "$STAGE_DIR"

EXTRACTED_ROOT="$STAGE_DIR/lmflow-${VERSION}-${TARGET}"
if [ ! -d "$EXTRACTED_ROOT" ]; then
  EXTRACTED_ROOT="$(find "$STAGE_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
fi
if [ -z "$EXTRACTED_ROOT" ] || [ ! -x "$EXTRACTED_ROOT/bin/lmflow" ]; then
  echo "error: downloaded archive did not contain bin/lmflow" >&2
  exit 1
fi

echo "==> Installing LMFlow ${VERSION} (${TARGET}) into ${PREFIX}..."
mkdir -p "$PREFIX"
# Replace existing SDK directories cleanly so stale plugins or libraries do not linger.
rm -rf "$PREFIX/bin/kernels" "$PREFIX/include/lmflow" "$PREFIX/lib/cmake/lmflow"
cp -R "$EXTRACTED_ROOT/." "$PREFIX/"

INSTALLED_VER="$("$PREFIX/bin/lmflow" --version)"
echo "==> Installed: ${INSTALLED_VER}"
echo "    Binary:  ${PREFIX}/bin/lmflow"
echo "    SDK:     ${PREFIX} (pass -DCMAKE_PREFIX_PATH=${PREFIX} to CMake)"

case ":${PATH}:" in
  *":${PREFIX}/bin:"*) ;;
  *)
    echo ""
    echo "Add LMFlow to your PATH:"
    echo "  export PATH=\"${PREFIX}/bin:\$PATH\""
    ;;
esac

if [ "$WITH_FFMPEG" = "1" ] && [ -f "$PREFIX/FFMPEG-ABI.txt" ]; then
  echo ""
  echo "FFmpeg plugin variant installed. Verify system FFmpeg ABI requirements in:"
  echo "  ${PREFIX}/FFMPEG-ABI.txt"
fi
