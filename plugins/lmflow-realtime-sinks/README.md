# lmflow-realtime-sinks

Real-time audio I/O and live browser MJPEG preview kernels for LMFlow (Plugin ABI v3, zero external compile-time dependencies).

## Kernels

| Kernel | Ports | Live `update_node_options` | Highlights |
| --- | --- | --- | --- |
| `AudioPlaybackSink` | `in=[0:Buffer]` (F32/I16 `[frames, ch]`) | `volume`, `mute`, `cancel_generation`, `drop_older_than_us` | Native PulseAudio/ALSA (Linux `dlopen`), CoreAudio AudioQueue (macOS `dlopen`), WAV file writer, or `null` sink; flushes hardware buffer on barge-in (`cancel_generation`) |
| `AudioCaptureSource` | `out=[0:Buffer]` (F32 `[frames, ch]`) | `gain`, `mute`, `vad_threshold` | Streams from PulseAudio mic (`native`), WAV file (`wav`), or deterministic test audio (`synthetic`); attaches `audio.sample_rate`, `audio.channels`, `audio.rms`, `audio.vad_active` metadata |
| `MjpegHttpSink` | `in=[0:Any]` (U8 RGB/Gray `Buffer` or JPEG `Bytes`) | `quality`, `max_fps`, `paused` | Embedded HTTP/1.1 preview server (`/`, `/stream.mjpg`, `/snapshot.jpg`, `/stats.json`) powered by vendored `stb_image_write.h` |
| `SyntheticVideoSource` | `out=[0:Buffer]` (U8 `[H, W, 3]`) | `fps`, `phase_step`, `accent_r/g/b` | Animated RGB8 test generator for zero-camera demos & CI |

## Build & Test

```bash
cmake -S plugins/lmflow-realtime-sinks -B build/realtime-sinks \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=install/lmflow-sdk
cmake --build build/realtime-sinks --parallel
ctest --test-dir build/realtime-sinks --output-on-failure
```

## Quick Demo

```bash
LMFLOW_KERNEL_PATH=build/realtime-sinks lmflow run \
  plugins/lmflow-realtime-sinks/examples/preview_and_audio.yaml \
  --ui-control -- mjpeg_port=8081 realtime_pace=true max_frames=300 max_audio_chunks=200
```

Open `http://127.0.0.1:8081/` for the live MJPEG preview and `http://127.0.0.1:8080/` for the LMFlow Web Inspector live control panel (adjust `preview.quality`, `preview.paused`, or `speaker.volume` live without restarting the graph).
