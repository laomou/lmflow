# Live Multimodal Voice Assistant ("See + Hear + Think + Speak")

Single-YAML full-duplex multimodal voice assistant uniting independent Plugin ABI v3 plugins (`lmflow-rtsp`, FFmpeg `VideoDecode`, `lmflow-whisper`, `lmflow-llama`, `lmflow-tts`, and `lmflow-realtime-sinks`) with **zero-downtime live barge-in** via `lmflow run --ui-control`.

See the full architecture and latency guide in [`docs/demos/voice-assistant.md`](../../../docs/demos/voice-assistant.md).

## Progressive Out-of-the-Box Tiers

Check what is ready on your machine first:

```bash
python3 lmflow/examples/voice_assistant/run_demo.py --check
```

### Tier 1: Zero-Model, Zero-External-Plugin Quickstart (Runs Immediately)

Uses **only** the in-repo `plugins/lmflow-realtime-sinks` plugin (no external companion plugins, no model downloads, no webcam or microphone required):

```bash
python3 lmflow/examples/voice_assistant/run_demo.py --mode quickstart
```

- Live browser video preview: `http://127.0.0.1:8081/`
- Web Inspector & Live Control Panel: `http://127.0.0.1:8080/`
- Trigger zero-downtime live barge-in from a second terminal:

```bash
./lmflow/examples/voice_assistant/barge_in.sh
```

Run the automated deterministic self-test (live UI, `barge_in.sh`, live preview/mic updates, JPEG & WAV validation):

```bash
python3 lmflow/examples/voice_assistant/run_demo.py --mode quickstart --smoke
```

### Tier 2: Zero-Model Clause-Streaming TTS (`lmflow-tts` Synth Backend)

Adds `lmflow-tts` (`backend: synth`, zero model downloads) to test mid-sentence cooperative TTS cancellation:

```bash
python3 lmflow/examples/voice_assistant/run_demo.py --mode offline-tts
```

### Tier 3: Full Real-Model Assistant (RTSP + Whisper + SmolVLM2 + Piper TTS)

```bash
# 1. Install companion plugins & download ~850 MB of compact open weights
./lmflow/examples/voice_assistant/setup_models.sh

# 2. Launch (auto-starts the bundled mock RTSP camera when --rtsp-url is omitted)
python3 lmflow/examples/voice_assistant/run_demo.py --mode full --mic-backend native

# Or pass your own IP camera URL:
python3 lmflow/examples/voice_assistant/run_demo.py --mode full \
  --rtsp-url rtsp://user:pass@192.168.1.50:554/stream1 --mic-backend native
```

To run the raw YAML directly with `lmflow run`:

```bash
lmflow run lmflow/examples/voice_assistant/voice_assistant.yaml \
  --ui 127.0.0.1:8080 --ui-control -- \
  rtsp_url=rtsp://127.0.0.1:8554/cam \
  mjpeg_port=8081 \
  mic_backend=native \
  mic_wav="" \
  audio_backend=auto \
  whisper_model=models/voice_assistant/ggml-base.en.bin \
  vlm_model=models/voice_assistant/SmolVLM2-500M-Video-Instruct-Q8_0.gguf \
  vlm_mmproj=models/voice_assistant/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf \
  tts_backend=sherpa_onnx \
  tts_model=models/voice_assistant/vits-piper-en_US-lessac-medium/en_US-lessac-medium.onnx \
  tts_tokens=models/voice_assistant/vits-piper-en_US-lessac-medium/tokens.txt \
  tts_data_dir=models/voice_assistant/vits-piper-en_US-lessac-medium/espeak-ng-data
```
