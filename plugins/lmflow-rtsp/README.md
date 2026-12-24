# lmflow-rtsp

Zero-dependency **Plugin ABI v3** (`Core ABI v6`) live RTSP 1.0 / RTP source kernel for [LMFlow](https://github.com/lmflow-ai/lmflow).

## Kernel

### `RtspSource`

- **Contract**: `() -> (Bytes)` — emits encoded access units (e.g. RFC 6184 H.264 Annex-B directly consumable by `VideoDecode`) or raw RTP frame payloads as `LMFLOW_TYPE_BYTES`.
- **Protocol**: Pure C++17 RFC 2326 RTSP 1.0 (`OPTIONS`, `DESCRIBE`, `SETUP`, `PLAY`, `TEARDOWN`, Basic & MD5 Digest authentication), RFC 4566 SDP parsing (including H.264 `sprop-parameter-sets` SPS/PPS injection before IDR frames), and RFC 3550 RTP over either:
  - `transport: tcp` (RTP/AVP/TCP interleaved framing), or
  - `transport: udp` (RTP/AVP unicast over an ephemeral even/odd UDP port pair).
- **Strictly Monotonic Microsecond Timestamps**: Converts 32-bit RTP timestamps with wraparound handling and carries wall-clock outage gaps across reconnects so downstream timestamps never go backward or collide.
- **Cooperative Reconnect & Prompt Cancellation**: Uses non-blocking sockets with bounded `poll_interval_ms` slices and `Context::SourceYield(reconnect_delay_ms)` (zero background threads). Calling `graph.cancel()` wakes and shuts down promptly without hanging on stalled sockets or leaking threads.

## Build Against an Installed LMFlow SDK

```bash
cmake -S plugins/lmflow-rtsp -B build-rtsp \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/lmflow-sdk
cmake --build build-rtsp --parallel
ctest --test-dir build-rtsp --output-on-failure
```

## Out-of-the-Box Starter Kit (Mock H.264 Server + Live Preview + Record/Replay)

For a zero-camera, runnable end-to-end starter kit (bundled RFC 6184 H.264 RTSP server, `VideoDecode -> MjpegHttpSink` browser preview, `.lmrec` record/replay, and live `--ui-control` helper), see [`lmflow/examples/rtsp/`](../../lmflow/examples/rtsp/README.md):

```bash
python3 lmflow/examples/rtsp/run_demo.py --check
python3 lmflow/examples/rtsp/run_demo.py --mode preview
```

## Run the Sample Pipeline with Diagnostics

```bash
LMFLOW_KERNEL_PATH=build-rtsp lmflow kernels --json --contracts

LMFLOW_KERNEL_PATH=build-rtsp lmflow run plugins/lmflow-rtsp/examples/pipeline.yaml \
  --json --trace rtsp.trace.json --diag-dot rtsp.diag.dot -- \
  rtsp_url=rtsp://127.0.0.1:8554/live transport=tcp max_frames=30
```

The sample YAML pairs `RtspSource` with `max_queue_size: 4` and a downstream `input_policy: { type: fixed_size, capacity: 1 }` so slow consumers drop stale frames and bound end-to-end latency. Inspect queue depth and drop counts directly in `rtsp.diag.dot`.

## Options

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `url` | string | *(required)* | `rtsp://[user:pass@]host[:port]/path`. Credentials are redacted from logs, errors, and packet metadata. |
| `transport` | string | `tcp` | `tcp` (RTP/AVP/TCP interleaved) or `udp` (RTP/AVP unicast over ephemeral even/odd ports). |
| `reconnect_delay_ms` | int | `1000` | Reconnect backoff delay in ms (`0..300000`). |
| `max_retries` | int | `3` | Consecutive reconnect attempts before failing (`-1` = unlimited; resets after any frame is received). |
| `io_timeout_ms` | int | `5000` | Per-operation connect/handshake/read timeout in ms (`10..600000`). |
| `poll_interval_ms` | int | `25` | Max non-blocking poll slice per `Process()` call in ms (`1..1000`). |
| `max_frames` | int | `0` | Stop cleanly with `TEARDOWN` after emitting N frames (`0` = stream until cancelled). |
| `media_type` | string | `video` | SDP media section to select (`video` or `audio`). |
| `depacketize` | bool | `true` | Reassemble RFC 6184 H.264 Annex-B access units when codec is `H264`; `false` emits raw RTP payloads. |
| `timestamp_mode` | string | `rtp` | `rtp` (32-bit wraparound-safe RTP clock + outage carry-over) or `wall` (steady clock). |
| `user_agent` | string | `LMFlow-RtspSource/0.1` | RTSP `User-Agent` header value. |

## Packet Metadata & Counters

- **Metadata**: `rtsp.url` (credentials stripped), `rtsp.transport`, `rtsp.codec`, `rtsp.clock_rate`, `rtsp.rtp_timestamp`, `rtsp.sequence`, `rtsp.payload_type`, `rtsp.reconnect_count`, `rtsp.marker`, and `rtsp.session_id`.
- **Counters**: `rtsp.packets`, `rtsp.frames`, `rtsp.bytes`, `rtsp.reconnects`, and `rtsp.dropped_fragments`.
