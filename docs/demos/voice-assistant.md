# Live Multimodal Voice Assistant: See + Hear + Think + Speak

This guide walks through LMFlow's flagship single-YAML multimodal assistant (`lmflow/examples/voice_assistant/voice_assistant.yaml`): a full-duplex **See + Hear + Think + Speak** pipeline combining live camera ingestion, microphone speech recognition, Vision-Language reasoning, clause-streaming neural TTS, live browser preview, and **sub-50 ms barge-in interruption** — orchestrated declaratively with zero Python glue and zero runtime restarts.

## Architecture

```mermaid
flowchart LR
  subgraph SEE["See (io_pool)"]
    CAM["RtspSource<br/>(lmflow-rtsp)"] -->|scene_frame RGB8| MJPEG["MjpegHttpSink<br/>http://127.0.0.1:8081"]
  end
  subgraph HEAR["Hear (io_pool + asr_pool)"]
    MIC["AudioCaptureSource<br/>(lmflow-realtime-sinks)"] -->|mic_pcm F32| VAD["AudioVadGate<br/>(lmflow-whisper)"]
    VAD -->|speech_segment| ASR["WhisperTranscribe<br/>(lmflow-whisper)"]
  end
  subgraph THINK["Think (vlm_pool)"]
    VLM["LlamaGenerate VLM<br/>(lmflow-llama)"]
  end
  subgraph SPEAK["Speak (tts_pool + io_pool)"]
    TTS["TtsSynthesize<br/>(lmflow-tts / sherpa-onnx)"] -->|tts_pcm F32| SPK["AudioPlaybackSink<br/>(PulseAudio / ALSA / CoreAudio)"]
  end
  CAM -.->|"sticky_inputs (cap=1, drop_oldest)"| VLM
  ASR -->|user_text Str| VLM
  VLM -->|reply_tokens Str| TTS
  CTL["Web Inspector --ui-control<br/>POST /api/nodes/{tts,speaker}/options"] -.->|"cancel_generation++ (barge-in)"| TTS
  CTL -.->|"cancel_generation++ (HW flush)"| SPK
```

## Why LMFlow Stands Apart Here

1. **One YAML, Four Isolated Plugins**: `lmflow-rtsp` (FFmpeg), `lmflow-whisper` (GGML/whisper.cpp), `lmflow-llama` (llama.cpp + libmtmd), `lmflow-tts` (sherpa-onnx + ONNX Runtime), and `lmflow-realtime-sinks` (PulseAudio/ALSA/CoreAudio + stb MJPEG) are compiled independently against **Plugin ABI v3** (`3` exported symbols per DSO, `RTLD_LOCAL` isolation). You never link conflicting GGML/ORT/FFmpeg runtimes into one monolith.
2. **Zero-Copy Fan-Out + Sticky Visual Context**: `camera:scene_frame` fans out via `Arc` packet cloning to `MjpegHttpSink` and `vlm` (`sticky_inputs` with `capacity: 1, overflow: drop_oldest`). Camera frames at 10–30 FPS never stall the VLM, and every spoken turn automatically sees the freshest frame.
3. **Mid-Stream Cooperative Barge-In**: `TtsSynthesize` emits audio in 40 ms chunks using LMFlow's `continue_streaming()` cooperative scheduler loop. Because the scheduler drains due `update_node_options` updates **on every continuation step** (`scheduler.rs::try_claim`), bumping `cancel_generation` via `lmflow run --ui-control` aborts synthesis *between two 40 ms chunks* and flushes `AudioPlaybackSink`'s native audio queue — without tearing down models or restarting the graph.
4. **Unified Packet Contracts**: Every audio edge uses `LMFLOW_DTYPE_F32` `[frames, channels]` with microsecond timestamps and `audio.sample_rate` / `audio.channels` metadata, so `AudioCaptureSource -> AudioVadGate -> WhisperTranscribe` and `TtsSynthesize -> AudioPlaybackSink` compose cleanly with zero adapter boilerplate.

## Time-to-First-Audio (TTFA) Latency Budget

Streaming sentence/clause segmentation decouples first audio playback from full LLM generation:

| Stage | Mechanism | Typical Latency |
| --- | --- | --- |
| Endpoint detection (`AudioVadGate`) | `min_silence_ms: 350` hysteresis | ~350 ms |
| Speech transcription (`WhisperTranscribe`) | `ggml-base.en` resident weights (4 threads) | ~120–250 ms |
| First clause generation (`LlamaGenerate`) | `stream_mode: token`, GPU offload (`n_gpu_layers: -1`) | ~150–300 ms |
| First audio chunk (`TtsSynthesize`) | `min_clause_chars: 16`, Piper VITS / Kokoro ONNX, `chunk_ms: 40` | ~40–90 ms |
| Speaker output (`AudioPlaybackSink`) | Direct PulseAudio / CoreAudio enqueue | ~10–25 ms |
| **Total Time-to-First-Audio (TTFA)** | End-of-speech to audible reply | **~0.7–1.0 s** |
| **Live Barge-In Stop Latency** | `POST /api/nodes/{tts,speaker}/options` -> silent hardware | **< 50 ms** |

## Live Controls While Running (`--ui-control`)

Every node exposes zero-downtime live controls through the embedded Web Inspector (`http://127.0.0.1:8080/`) or REST API:

| Node | Live Option | Effect (No Restart) |
| --- | --- | --- |
| `tts` | `cancel_generation` | Immediately drops buffered clauses and aborts in-flight streaming utterance |
| `tts` | `speed` (`0.25..4.0`), `speaker_id` | Changes speech rate or voice identity starting from the next clause |
| `speaker` | `cancel_generation` | Flushes hardware audio buffer (`pa_simple_flush` / `snd_pcm_drop` / `AudioQueueReset`) |
| `speaker` | `volume` (`0.0..2.0`), `mute` | Adjusts playback gain or instant mute live |
| `preview` | `quality` (`1..100`), `max_fps`, `paused` | Tunes browser MJPEG bandwidth or freezes preview live |
| `camera` | `url`, `max_fps` | Switches live RTSP stream without stopping ASR/VLM/TTS |

## Running the Demo

### 1. Offline Zero-Model Demo (Runs in < 5 Seconds)

Verify the live MJPEG server, streaming TTS synthesis, and live barge-in HTTP API with zero downloads:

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
    prompt_text="Hello from LMFlow! Trigger barge-in anytime from port 8080."
```

Open `http://127.0.0.1:8081/` to watch the live MJPEG stream and `http://127.0.0.1:8080/` to inspect the live DAG and update node options in real time.

### 2. Full Real-Model Assistant

```bash
# Install plugins + download Whisper base.en, SmolVLM2-500M, and Piper VITS
./lmflow/examples/voice_assistant/setup_models.sh

# Launch with Web Inspector live control plane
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

Interrupt an in-progress utterance from any terminal:

```bash
./lmflow/examples/voice_assistant/barge_in.sh
```
