# Out-of-the-Box RTSP Starter Kit

Ready-to-run RTSP ingestion, H.264 decode + browser preview, deterministic `.lmrec` record/replay, and zero-downtime live control plane assets — **no IP camera or external RTSP server required**.

## What's Included

| File | Purpose |
| :--- | :--- |
| [`mock_rtsp_server.py`](mock_rtsp_server.py) | Zero-dependency RFC 2326 / RFC 3550 / RFC 6184 H.264 RTSP/TCP camera simulator (embeds a valid 160x90 SMPTE keyframe fallback, auto-generates animated `testsrc2` when `ffmpeg` is on `PATH`, or streams any `.h264`/`.mp4` clip). |
| [`run_demo.py`](run_demo.py) | One-command launcher that starts the mock camera (or connects to `--rtsp-url`), discovers plugins, opens Web Inspector + live control plane, and supports `--check` and `--smoke`. |
| [`live_control.py`](live_control.py) | Zero-dependency CLI client for `GET /api/snapshot` and `GET/POST /api/nodes/<name>/options` (`--ui-control`). |
| [`rtsp_ingest.yaml`](rtsp_ingest.yaml) | Pure-socket zero-FFmpeg RTSP ingest (`RtspSource -> SinkKernel`). |
| [`rtsp_decode_preview.yaml`](rtsp_decode_preview.yaml) | Live RTSP -> FFmpeg `VideoDecode (h264, on_error: skip)` -> `MjpegHttpSink` with lossy `fixed_size(2)` preview queue. |
| [`rtsp_record.yaml`](rtsp_record.yaml) | Capture live RTSP H.264 access units and timestamps to a deterministic `.lmrec` archive (`PacketRecorder`). |
| [`rtsp_replay_preview.yaml`](rtsp_replay_preview.yaml) | Deterministically replay a `.lmrec` capture through `VideoDecode -> MjpegHttpSink` offline. |

## Prerequisites

Build LMFlow SDK + in-repo plugins once (Linux / macOS):

```bash
# 1. Build & install LMFlow SDK + CLI (add -DLMFLOW_BUILD_FFMPEG_PLUGINS=ON for VideoDecode)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLMFLOW_BUILD_CLI=ON -DLMFLOW_BUILD_FFMPEG_PLUGINS=ON
cmake --build build --parallel
cmake --install build --prefix ./dist

# 2. Build in-repo plugins needed by the RTSP demos
for p in lmflow-rtsp lmflow-realtime-sinks lmflow-record; do
  cmake -S "plugins/$p" -B "plugins/$p/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/dist"
  cmake --build "plugins/$p/build" --parallel
done
```

Verify everything is discovered:

```bash
python3 lmflow/examples/rtsp/run_demo.py --lmflow ./dist/bin/lmflow --check
```

## Quick Start (One Command)

### 1. Live RTSP -> H.264 Decode -> Browser MJPEG Preview

```bash
python3 lmflow/examples/rtsp/run_demo.py --lmflow ./dist/bin/lmflow --mode preview
```

Open:
- **Live Camera Preview**: `http://127.0.0.1:8081/`
- **Web Inspector & Live Control**: `http://127.0.0.1:8080/`

### 2. Zero-FFmpeg Pure-Socket RTSP Ingest

```bash
python3 lmflow/examples/rtsp/run_demo.py --lmflow ./dist/bin/lmflow --mode ingest --max-frames 60
```

### 3. Record Live RTSP to `.lmrec` and Replay Offline

```bash
python3 lmflow/examples/rtsp/run_demo.py --lmflow ./dist/bin/lmflow --mode record-replay \
  --max-frames 60 --record-path /tmp/cam.lmrec
```

### 4. Connect to a Real IP Camera or Custom Video File

```bash
# Real IP camera (TCP interleaved transport, optional credentials in URL)
python3 lmflow/examples/rtsp/run_demo.py --lmflow ./dist/bin/lmflow --mode preview \
  --rtsp-url rtsp://user:pass@192.168.1.50:554/stream1

# Loop any local .mp4 or Annex-B .h264 file over RTSP
python3 lmflow/examples/rtsp/run_demo.py --lmflow ./dist/bin/lmflow --mode preview \
  --input /path/to/sample.mp4
```

## Zero-Downtime Live Control Examples

While `run_demo.py` is running with `--ui-control`, tune live parameters in a second terminal with zero stream restart:

```bash
# Inspect live topology and active options
python3 lmflow/examples/rtsp/live_control.py status
python3 lmflow/examples/rtsp/live_control.py get camera

# Tune RtspSource reconnect / timeout / frame cap live
# (Note: RtspSource keeps its active URL while running; reconnect_delay_ms,
#  max_retries, io_timeout_ms, poll_interval_ms, max_frames, and depacketize
#  are live-updatable.)
python3 lmflow/examples/rtsp/live_control.py camera --reconnect-delay-ms 300 --max-retries 20

# Tune browser MJPEG preview quality, FPS throttle, or pause live
python3 lmflow/examples/rtsp/live_control.py preview --quality 55 --max-fps 8
python3 lmflow/examples/rtsp/live_control.py preview --paused true
python3 lmflow/examples/rtsp/live_control.py preview --paused false
```

## Automated Smoke Verification

```bash
python3 lmflow/examples/rtsp/run_demo.py --lmflow ./dist/bin/lmflow --mode ingest --smoke
python3 lmflow/examples/rtsp/run_demo.py --lmflow ./dist/bin/lmflow --mode preview --smoke
python3 lmflow/examples/rtsp/run_demo.py --lmflow ./dist/bin/lmflow --mode record-replay --smoke
```
