#!/usr/bin/env bash
# One-command setup for the LMFlow "See + Hear + Think + Speak" Voice Assistant demo.
#
# Installs companion plugins via `lmflow plugin install` and downloads compact
# open-weights models into ./models/voice_assistant/ (idempotent).
#
# Usage:
#   ./lmflow/examples/voice_assistant/setup_models.sh [--dir models/voice_assistant] [--dry-run]
set -euo pipefail

MODEL_DIR="models/voice_assistant"
DRY_RUN=0
SKIP_PLUGINS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) MODEL_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-plugins) SKIP_PLUGINS=1; shift ;;
    -h|--help)
      sed -n "2,10p" "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf "[dry-run] %s\n" "$*"
  else
    "$@"
  fi
}

download_file() {
  local url="$1"
  local dest="$2"
  if [[ -s "$dest" ]]; then
    echo "[ok] already exists: $dest"
    return 0
  fi
  echo "[download] $dest"
  run_cmd mkdir -p "$(dirname "$dest")"
  run_cmd curl -fSL --retry 3 -o "$dest.part" "$url"
  run_cmd mv "$dest.part" "$dest"
}

echo "=== 1/4 Companion Plugins (lmflow plugin install) ==="
if [[ "$SKIP_PLUGINS" -eq 0 ]]; then
  if command -v lmflow >/dev/null 2>&1; then
    for p in lmflow-whisper lmflow-llama lmflow-tts; do
      echo "[plugin] installing $p ..."
      run_cmd lmflow plugin install "$p"
    done
  else
    echo "[warn] lmflow CLI not in PATH; skipping plugin install (use --skip-plugins to silence)." >&2
  fi
fi

echo "=== 2/4 Whisper ASR Model (ggml-base.en.bin, ~148 MB) ==="
download_file \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin" \
  "$MODEL_DIR/ggml-base.en.bin"

echo "=== 3/4 Compact VLM (SmolVLM2-500M-Video-Instruct Q8_0 + mmproj, ~640 MB) ==="
download_file \
  "https://huggingface.co/ggml-org/SmolVLM2-500M-Video-Instruct-GGUF/resolve/main/SmolVLM2-500M-Video-Instruct-Q8_0.gguf" \
  "$MODEL_DIR/SmolVLM2-500M-Video-Instruct-Q8_0.gguf"
download_file \
  "https://huggingface.co/ggml-org/SmolVLM2-500M-Video-Instruct-GGUF/resolve/main/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf" \
  "$MODEL_DIR/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf"

echo "=== 4/4 Neural TTS (Piper VITS en_US-lessac-medium ONNX, ~65 MB) ==="
PIPER_DIR="$MODEL_DIR/vits-piper-en_US-lessac-medium"
if [[ -d "$PIPER_DIR" && -s "$PIPER_DIR/en_US-lessac-medium.onnx" ]]; then
  echo "[ok] already exists: $PIPER_DIR"
else
  PIPER_TAR="$MODEL_DIR/vits-piper-en_US-lessac-medium.tar.bz2"
  download_file \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-lessac-medium.tar.bz2" \
    "$PIPER_TAR"
  run_cmd tar -xjf "$PIPER_TAR" -C "$MODEL_DIR"
  run_cmd rm -f "$PIPER_TAR"
fi

echo ""
echo "Setup complete in $MODEL_DIR."
echo "Next: launch the voice assistant (auto-starts bundled mock RTSP camera if --rtsp-url is omitted):"
echo "  python3 lmflow/examples/voice_assistant/run_demo.py --mode full --model-dir $MODEL_DIR --mic-backend native"
echo ""
echo "Or run the raw YAML directly with lmflow CLI:"
echo "  lmflow run lmflow/examples/voice_assistant/voice_assistant.yaml --ui 127.0.0.1:8080 --ui-control -- \\"
echo "    rtsp_url=rtsp://127.0.0.1:8554/cam \\"
echo "    mjpeg_port=8081 mic_backend=native mic_wav=\"\" audio_backend=auto \\"
echo "    whisper_model=$MODEL_DIR/ggml-base.en.bin \\"
echo "    vlm_model=$MODEL_DIR/SmolVLM2-500M-Video-Instruct-Q8_0.gguf \\"
echo "    vlm_mmproj=$MODEL_DIR/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf \\"
echo "    tts_backend=sherpa_onnx \\"
echo "    tts_model=$PIPER_DIR/en_US-lessac-medium.onnx \\"
echo "    tts_tokens=$PIPER_DIR/tokens.txt \\"
echo "    tts_data_dir=$PIPER_DIR/espeak-ng-data"
