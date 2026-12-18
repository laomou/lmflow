#!/usr/bin/env bash
# Record the exact FFmpeg ABI required by an installed native plugin pack.
set -euo pipefail
export LC_ALL=C

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <sdk-dir>" >&2
  exit 2
fi

SDK_DIR="$1"
PLUGIN_DIR="$SDK_DIR/bin/kernels"
if [[ ! -d "$PLUGIN_DIR" ]]; then
  echo "missing native plugin directory: $PLUGIN_DIR" >&2
  exit 1
fi

MODULES=(libavformat libavcodec libavutil libavdevice libswresample libswscale)
for module in "${MODULES[@]}"; do
  pkg-config --exists "$module" || {
    echo "pkg-config module not found: $module" >&2
    exit 1
  }
done

OS="$(uname -s)"
case "$OS" in
  Linux) READER=readelf ;;
  Darwin) READER=otool ;;
  *)
    echo "unsupported manifest platform: $OS" >&2
    exit 1
    ;;
esac
command -v "$READER" >/dev/null 2>&1 || {
  echo "required dependency reader not found: $READER" >&2
  exit 1
}

shopt -s nullglob
AUDIO_PLUGINS=("$PLUGIN_DIR/liblmflow_audio_plugin."*)
VIDEO_PLUGINS=("$PLUGIN_DIR/liblmflow_video_plugin."*)
if [[ ${#AUDIO_PLUGINS[@]} -eq 0 || ${#VIDEO_PLUGINS[@]} -eq 0 ]]; then
  echo "expected both audio and video FFmpeg plugins in $PLUGIN_DIR" >&2
  exit 1
fi
PLUGINS=("${AUDIO_PLUGINS[@]}" "${VIDEO_PLUGINS[@]}")

MANIFEST="$SDK_DIR/FFMPEG-ABI.txt"
{
  echo "LMFlow native FFmpeg plugin ABI manifest"
  echo "platform: $OS $(uname -m)"
  echo
  echo "Build-time pkg-config versions:"
  for module in "${MODULES[@]}"; do
    printf "  %s=%s\n" "$module" "$(pkg-config --modversion "$module")"
  done
  echo
  echo "Required runtime shared libraries (exact ABI major required):"
  for plugin in "${PLUGINS[@]}"; do
    echo "  ${plugin##*/}:"
    if [[ "$OS" == Linux ]]; then
      dependencies="$(readelf -d "$plugin" | awk '/\(NEEDED\)/ { gsub(/[][]/, "", $NF); print $NF }')"
    else
      dependencies="$(otool -L "$plugin" | awk 'NR > 1 { print $1 }')"
    fi
    # Bash 3.2 needs the optional leading "(" to balance case patterns in $().
    filtered="$(
      while IFS= read -r dependency; do
        name="${dependency##*/}"
        case "$name" in
          (libavformat.*|libavcodec.*|libavutil.*|libavdevice.*|libswresample.*|libswscale.*)
            printf "    %s\n" "$name"
            ;;
        esac
      done <<< "$dependencies" | sort -u
    )"
    if [[ -z "$filtered" ]]; then
      echo "no FFmpeg shared-library dependencies found in $plugin" >&2
      exit 1
    fi
    printf "%s\n" "$filtered"
  done
  echo
  echo "Install runtime libraries with these exact ABI majors; FFmpeg >= 5.1 is only"
  echo "the build-time minimum and does not guarantee runtime compatibility."
  echo "Python wheels use a separate runtime loader and are not covered by this manifest."
} > "$MANIFEST"

printf "wrote %s\n" "$MANIFEST"
