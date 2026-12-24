# Live Multimodal Voice Assistant: See + Hear + Think + Speak

This guide walks through LMFlow's flagship single-YAML multimodal assistant ([`voice_assistant.yaml`](../../lmflow/examples/voice_assistant/voice_assistant.yaml)) and its zero-model quickstart assets: a full-duplex **See + Hear + Think + Speak** pipeline combining live RTSP camera ingestion + H.264 decode, microphone speech recognition, Vision-Language reasoning, clause-streaming neural TTS, live browser preview, and **sub-50 ms barge-in interruption** — orchestrated declaratively with zero Python glue and zero runtime restarts.

## Architecture

```mermaid
flowchart LR
  subgraph SEE["See (io_pool)"]
    CAM["RtspSource<br/>(lmflow-rtsp)"] -->|camera_h264 Bytes| DEC["VideoDecode<br/>(FFmpeg h264)"]
    DEC -->|scene_frame RGB8| MJPEG["MjpegHttpSink<br/>http://127.0.0.1:8081"]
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
  DEC -.->|"sticky_inputs (latest frame)"| VLM
  ASR -->|user_text Str| VLM
  VLM -->|reply_tokens Str| TTS
  CTL["Web Inspector --ui-control<br/>POST /api/nodes/{tts,speaker}/options"] -.->|"cancel_generation++ (barge-in)"| TTS
  CTL -.->|"cancel_generation++ (HW flush)"| SPK
```

## Key Architectural Properties

1. **One YAML, Isolated Plugins**: `lmflow-rtsp` (pure-socket RFC 2326/3550/6184), LMFlow FFmpeg `VideoDecode` (optional video plugin), `lmflow-whisper` (GGML/whisper.cpp), `lmflow-llama` (llama.cpp + libmtmd), `lmflow-tts` (sherpa-onnx + ONNX Runtime), and `lmflow-realtime-sinks` (PulseAudio/ALSA/CoreAudio + stb MJPEG) are compiled independently against **Plugin ABI v3** (`3` exported symbols per DSO, `RTLD_LOCAL` isolation). Conflicting GGML, ONNX Runtime, and FFmpeg runtimes never collide inside one monolith.
2. **Zero-Copy Fan-Out + Sticky Visual Context**: Decoded `decode:scene_frame` fans out via `Arc` packet cloning to `MjpegHttpSink` (bounded by `input_policy: { type: fixed_size, capacity: 2 }` so slow browser clients never stall decoding) and `vlm` (`sticky_inputs`, capacity-1 latest-value non-consuming slot). Camera frames at 10–30 FPS never stall the VLM, and every spoken turn automatically sees the freshest frame.
3. **Mid-Stream Cooperative Barge-In**: `TtsSynthesize` emits audio in 40 ms chunks using LMFlow's `continue_streaming()` cooperative scheduler loop. Because the scheduler drains due `update_node_options` updates **on every continuation step**, bumping `cancel_generation` via `lmflow run --ui-control` aborts synthesis *between two 40 ms chunks* and flushes `AudioPlaybackSink`'s native audio queue — without tearing down models or restarting the graph.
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
| `mic` | `gain` (`0.0..4.0`), `mute` | Adjusts input microphone gain or instant mute live |
| `preview` | `quality` (`1..100`), `max_fps`, `paused` | Tunes browser MJPEG bandwidth or freezes preview live |
| `camera` | `reconnect_delay_ms`, `max_retries`, `io_timeout_ms`, `poll_interval_ms`, `max_frames`, `depacketize` | Tunes RTSP reconnect, timeout, and depacketizer behavior live without restarting |

## Running the Demo (3 Progressive Tiers)

Check plugin and model readiness on your machine first:

```bash
python3 lmflow/examples/voice_assistant/run_demo.py --check
```

### 1. Tier 1 — Zero-Model, Zero-External-Plugin Quickstart

Requires only the in-repo `plugins/lmflow-realtime-sinks` plugin (no external plugins, no model downloads, no camera or microphone hardware):

```bash
python3 lmflow/examples/voice_assistant/run_demo.py --mode quickstart
```

Open `http://127.0.0.1:8081/` to watch the live MJPEG stream and `http://127.0.0.1:8080/` to inspect the live DAG and tune options in real time. Trigger live barge-in from another terminal:

```bash
./lmflow/examples/voice_assistant/barge_in.sh
```

### 2. Tier 2 — Zero-Model Offline Streaming TTS (`lmflow-tts`)

Verify clause-streaming TTS synthesis and cooperative mid-utterance cancellation with zero model weights using `lmflow-tts` (`backend: synth`):

```bash
python3 lmflow/examples/voice_assistant/run_demo.py --mode offline-tts
```

### 3. Tier 3 — Full Real-Model Assistant

```bash
# Install companion plugins + download Whisper base.en, SmolVLM2-500M, and Piper VITS
./lmflow/examples/voice_assistant/setup_models.sh

# Launch (auto-starts the bundled mock RTSP camera when --rtsp-url is omitted)
python3 lmflow/examples/voice_assistant/run_demo.py --mode full --mic-backend native
```

Need a standalone RTSP test camera, H.264 decode preview, or `.lmrec` record/replay pipeline? See the [RTSP Starter Kit](../../lmflow/examples/rtsp/README.md).
