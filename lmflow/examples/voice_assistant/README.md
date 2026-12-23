# Live Multimodal Voice Assistant ("See + Hear + Think + Speak")

Single-YAML full-duplex multimodal voice assistant uniting **four independent Plugin ABI v3 plugins** (`lmflow-rtsp`, `lmflow-whisper`, `lmflow-llama`, `lmflow-tts`) plus real-time I/O sinks (`lmflow-realtime-sinks`) with **zero-downtime live barge-in** via `lmflow run --ui-control`.

See the full architecture and latency guide in [`docs/demos/voice-assistant.md`](../../../docs/demos/voice-assistant.md).

## Quick Start (Zero-Model Offline Smoke)

Test the full video preview + streaming TTS + live barge-in control plane without downloading any weights:

```bash
LMFLOW_KERNEL_PATH=build/realtime-sinks:/path/to/lmflow-tts \
  lmflow run lmflow/examples/voice_assistant/voice_assistant_offline.yaml \
    --ui 127.0.0.1:8080 --ui-control -- \
    mjpeg_port=8081 \
    snapshot_path=/tmp/voice_preview.jpg \
    output_wav=/tmp/voice_demo.wav \
    audio_backend=auto \
    max_frames=450 \
    realtime_pace=true \
    token_interval_ms=40 \
    prompt_text="Hello from LMFlow! Open the Web Inspector at port 8080 and try live barge-in while I speak."
```

- Live camera preview: `http://127.0.0.1:8081/`
- Web Inspector & Live Control Panel: `http://127.0.0.1:8080/`
- Trigger mid-sentence barge-in from another terminal:

```bash
./lmflow/examples/voice_assistant/barge_in.sh
```

## Full Real-Model Assistant (Whisper + SmolVLM2 + Piper/Kokoro TTS)

```bash
# 1. Install companion plugins & download ~850 MB of compact open weights
./lmflow/examples/voice_assistant/setup_models.sh

# 2. Launch the single-YAML voice assistant with live Web Inspector
lmflow run lmflow/examples/voice_assistant/voice_assistant.yaml \
  --ui 127.0.0.1:8080 --ui-control -- \
  rtsp_url=rtsp://127.0.0.1:8554/cam \
  whisper_model=models/voice_assistant/ggml-base.en.bin \
  vlm_model=models/voice_assistant/SmolVLM2-500M-Video-Instruct-Q8_0.gguf \
  vlm_mmproj=models/voice_assistant/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf \
  tts_backend=sherpa_onnx \
  tts_model=models/voice_assistant/vits-piper-en_US-lessac-medium/en_US-lessac-medium.onnx \
  tts_tokens=models/voice_assistant/vits-piper-en_US-lessac-medium/tokens.txt \
  tts_data_dir=models/voice_assistant/vits-piper-en_US-lessac-medium/espeak-ng-data
```
