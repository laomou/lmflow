# LMFlow Android CameraX Real-Time Vision Demo

Self-contained Android Studio / Gradle project demonstrating **zero-copy real-time camera frame ingestion** from CameraX `ImageAnalysis` into LMFlow's prebuilt `android-arm64` native SDK (`liblmflow_core.a` + `liblmflow_kernels.a`), with zero full-monorepo build required and zero changes to Core ABI v6.

## Highlights

- **Prebuilt SDK consumption (out-of-tree)**: Gradle automatically downloads and verifies `lmflow-v0.5.1-android-arm64.tar.gz` from GitHub Releases (or consumes a local SDK via `-PlmflowSdkDir=/path/to/sdk` / `LMFLOW_SDK_DIR`) and links `lmflow::kernels` via standard `find_package(lmflow REQUIRED CONFIG)`.
- **Zero-copy CameraX `ImageProxy` → `LMFlowBuffer`**: `ImageAnalysis` delivers `RGBA_8888` direct `ByteBuffer` planes straight to JNI. Native code wraps the buffer pointer + `rowStride`/`pixelStride` in a read-only `LMFlowBuffer` via `lmflow_packet_adopt_buffer()` — zero Java `byte[]` copies. When the last packet reference drops (after processing, under backpressure, or on pause), `ReleaseImageProxyLease()` closes the `ImageProxy` from any worker thread using a `pthread_key_t` auto-detach JVM hook.
- **Bundled SDK kernel + custom C++17 kernel**: Chains `ResizeKernel` from `liblmflow_kernels.a` (handling padded CameraX `rowStride` natively) into `CameraVisionKernel` (Sobel edge detector + frame-to-frame motion + hotspot ROI + pooled `320x240` RGBA overlay via `Packet::NewBufferUninitialized()` backed by `buffer_pool_max_bytes: 8388608`).
- **Multi-layer bounded backpressure (preview never stalls)**:
  - CameraX `STRATEGY_KEEP_ONLY_LATEST` (`imageQueueDepth = 6`)
  - Graph `max_queue_size: 2` (soft watermark) + `max_queued_packets: 4` (hard ingress watermark: 2 `LATEST` output poller slots + up to 2 queued pipeline packets → `lmflow_input_try_send()` returns `LMFLOW_ERR_WOULD_BLOCK` immediately without blocking the camera thread)
  - Per-node `input_policy: { type: fixed_size, capacity: 2 }` (drops stale frames instead of accumulating latency)
  - Bounded output pollers (`capacity = 1`, `LMFLOW_POLLER_LATEST`) so UI rendering never blocks native workers
- **Logcat integration**: `JNI_OnLoad` calls `lmflow::InstallPlatformLogSink()` so all Rust scheduler and C++ kernel diagnostics appear directly in Android `logcat`.
- **Clean Activity lifecycle via `Graph::reset()`**: `CameraPipelineViewModel` retains the engine across screen rotation; `onPause()` closes inputs and waits for all in-flight `ImageProxy` leases to drain to `0`, and `onResume()` restarts the existing initialized graph via `lmflow_graph_reset()` + `lmflow_graph_start()` without rebuilding the graph.

## Architecture

```text
CameraX ImageAnalysis (640x480 RGBA_8888, DirectByteBuffer + padded rowStride)
  │  JNI nativeSubmitFrame() — zero byte[] copy, GlobalRef<ImageProxy>
  ▼
lmflow_packet_adopt_buffer(&buf, ts_us, ReleaseImageProxyLease, lease)
  │  lmflow_input_try_send()  [max_queued_packets: 4 -> WOULD_BLOCK never stalls camera]
  ▼
┌──────────────────────────────────── LMFlow Graph (ThreadPoolExecutor, 2 threads) ────┐
│  [camera_rgba] ──► preprocess (ResizeKernel from liblmflow_kernels.a, fixed_size:2)  │
│                       │  resized_rgba [240, 320, 4] U8                               │
│                       ▼                                                              │
│                    analyze (CameraVisionKernel, fixed_size:2, buffer_pool 8 MiB)     │
│                       ├──► metrics_json (STR)  ──► Poller(cap=1, LATEST)             │
│                       └──► edge_rgba (BUFFER)  ──► Poller(cap=1, LATEST)             │
└──────────────────────────────────────────────────────────────────────────────────────┘
  │  30 Hz UI loop: nativePollFrame() — non-blocking try_next
  ▼
AndroidBitmap_lockPixels() (direct blit into reusable 320x240 ARGB_8888 Bitmap)
  └──► VisionOverlayView + live HUD (FPS, node avg/max us, drops, leases, session #)
```

### Zero-Copy `ImageProxy` Ownership Contract

| Return code from `nativeSubmitFrame` | Meaning | Who calls `imageProxy.close()`? |
|---|---|---|
| `SubmitResult.ACCEPTED` (`0`) | Adopted and enqueued into LMFlow | Native `ReleaseImageProxyLease` when `ResizeKernel` finishes or drops packet |
| `SubmitResult.DROPPED` (`1`) | Adopted, then rejected by `lmflow_input_try_send` (`WOULD_BLOCK` / closing) | Native `ReleaseImageProxyLease` (already invoked inside `try_send` before return) |
| `SubmitResult.NOT_ADOPTED` (`2`) | Engine paused or buffer layout rejected before adoption | Kotlin `LmFlowVisionEngine.submitImageProxy()` closes immediately |

## Project Layout

```text
camerax_vision/
├── build.gradle.kts / settings.gradle.kts / gradle.properties
├── gradle/wrapper/gradle-wrapper.properties
└── app/
    ├── build.gradle.kts                  # Auto-downloads v0.5.1 android-arm64 SDK + wires CMake
    └── src/main/
        ├── AndroidManifest.xml
        ├── assets/vision_pipeline.yaml   # Graph config (backpressure + buffer pool + stats: full)
        ├── cpp/
        │   ├── CMakeLists.txt            # Out-of-tree find_package(lmflow) -> lmflow::kernels
        │   ├── vision_kernel.{hpp,cc}    # CameraVisionKernel (Sobel + motion + ROI + pooled overlay)
        │   ├── vision_engine.{hpp,cc}    # Thread-safe Graph/Poller/reset() engine (JNI-free)
        │   ├── jni_bridge.cc             # JNI_OnLoad + logcat sink + DirectByteBuffer zero-copy + Bitmap blit
        │   └── native_bench.cc           # Standalone arm64 / host unit test & FPS/memory benchmark
        ├── java/dev/lmflow/camerax/
        │   ├── CameraPipelineActivity.kt # CameraX Preview + ImageAnalysis + HUD + controls
        │   ├── CameraPipelineViewModel.kt# Retains Graph across rotation for Graph::reset()
        │   ├── LmFlowVisionEngine.kt     # JNI facade with ReentrantReadWriteLock lifetime guard
        │   └── VisionOverlayView.kt      # Zero-allocation Canvas overlay matching PreviewView
        └── res/                          # Layout, strings, Material theme
```

## Build & Run

### Option 1 — Android Studio (Recommended)

1. Open `lmflow/examples/android/camerax_vision` directly in Android Studio (AGP 8.7+, JDK 17+, Android SDK 35, Android NDK r26+ / r27+, CMake 3.22.1+).
2. Sync Gradle: task `:app:downloadLmflowSdk` automatically downloads `lmflow-v0.5.1-android-arm64.tar.gz` (8.8 MiB), verifies its SHA-256, and extracts it to `app/.lmflow-sdk/`.
3. Connect an `arm64-v8a` Android device (API 24+) or ARM64 emulator and click **Run**.
4. Inspect live engine + kernel logs in `logcat`:
   ```bash
   adb logcat -s lmflow LMFlowCameraX
   ```

### Option 2 — Gradle CLI (with optional local/offline SDK)

```bash
cd lmflow/examples/android/camerax_vision

# Default: auto-download v0.5.1 android-arm64 SDK
gradle :app:assembleDebug

# Or point to an already-unpacked SDK (offline / locally built):
gradle :app:assembleDebug -PlmflowSdkDir=/path/to/lmflow-v0.5.1-android-arm64
```

Install on a connected device:

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

### Option 3 — Standalone NDK Cross-Compile & Device Native Benchmark (No Gradle Required)

You can cross-compile both `liblmflow_camerax_jni.so` and the standalone `lmflow_camerax_bench` test/benchmark executable directly with CMake + Android NDK against `lmflow-v0.5.1-android-arm64.tar.gz`:

```bash
# 1. Unpack the prebuilt Android SDK
tar -xzf lmflow-v0.5.1-android-arm64.tar.gz -C /tmp

# 2. Cross-compile JNI library + arm64 native benchmark
cmake -S app/src/main/cpp -B /tmp/lmflow-camerax-arm64 \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release \
  -DLMFLOW_SDK_DIR=/tmp/lmflow-v0.5.1-android-arm64 \
  -DLMFLOW_BUILD_NATIVE_BENCH=ON
cmake --build /tmp/lmflow-camerax-arm64 --parallel

# 3. Run unit tests + FPS/memory benchmark on any arm64-v8a Android device or emulator
adb push /tmp/lmflow-camerax-arm64/lmflow_camerax_bench /data/local/tmp/
adb push app/src/main/assets/vision_pipeline.yaml /data/local/tmp/
adb shell /data/local/tmp/lmflow_camerax_bench \
  --yaml /data/local/tmp/vision_pipeline.yaml --test --bench --frames 300
```

## Verified Measurements & Binary Footprint

### Android `arm64-v8a` Native Artifact (NDK r27c, prebuilt `lmflow-v0.5.1-android-arm64.tar.gz`)

- **Stripped `liblmflow_camerax_jni.so`**: **3.8 MiB** (includes static Rust `liblmflow_core.a`, all 25 bundled C++ kernels in `liblmflow_kernels.a`, `CameraVisionKernel`, `VisionEngine`, JNI bridge, and `c++_static`).
- **Dynamic dependencies (`NEEDED`)**: only Android system libraries (`libandroid.so`, `libjnigraphics.so`, `liblog.so`, `libdl.so`, `libm.so`, `libc.so`) — zero extra `.so` dependencies to package.

### Pipeline Benchmark (`app/src/main/assets/vision_pipeline.yaml`, `640x480` padded RGBA → `320x240` Sobel/Motion/ROI)

Because CI and headless build hosts do not attach a physical Android phone, the exact same `vision_pipeline.yaml` + `ResizeKernel` + `CameraVisionKernel` + zero-copy `lmflow_packet_adopt_buffer` harness (`lmflow_camerax_bench`) is verified against the prebuilt v0.5.1 Linux SDK (and cross-compiled/linked for Android `arm64-v8a` in CI):

| Environment | Workload | Result | Node Latency (avg / max) | Peak RSS (`VmHWM`) |
|---|---|---|---|---|
| Linux x86_64 host (prebuilt `lmflow-v0.5.1-linux-x86_64`) | 30 FPS camera-paced (90 frames, 64B padded `rowStride`) | **90/90 accepted, 0 drops**, e2e **p50 2.34 ms / p95 2.63 ms** | `ResizeKernel`: 1.66 ms / 2.06 ms; `CameraVisionKernel`: 0.50 ms / 0.73 ms | **20.82 MiB** |
| Linux x86_64 host (prebuilt `lmflow-v0.5.1-linux-x86_64`) | Uncapped throughput (300 frames) | **665.0 FPS** | `ResizeKernel`: 1.13 ms / 1.82 ms; `CameraVisionKernel`: 0.35 ms / 0.70 ms | **20.82 MiB** |
| Backpressure burst regression | 120 back-to-back frames (0 ms delay) | Completed in 35 ms, **90 ingress drops**, **0 blocking**, **0 leaked leases** | Bounded by `max_queued_packets: 4` + `fixed_size: 2` | — |
| Multi-session lifecycle regression | 3 consecutive `Pause()` → `Resume()` (`lmflow_graph_reset()`) cycles | `Initialize` called **once**, `BeginRun`/`EndRun` called **3×**, **0 leaked leases** | Kernels & pollers reused | — |

> **On-device numbers welcome**: Run the `adb shell /data/local/tmp/lmflow_camerax_bench` command above on your Android phone (e.g. Snapdragon 8 Gen 2/3, Tensor G3/G4, Dimensity) and open a PR to append physical device rows to this table.

## Extending with ONNX Runtime or NCNN Inference

`CameraVisionKernel` in `app/src/main/cpp/vision_kernel.cc` is structured as a drop-in seam for an on-device model:

1. Add `com.microsoft.onnxruntime:onnxruntime-android` (with `prefab = true` in `buildFeatures`) or link `ncnn` in `app/src/main/cpp/CMakeLists.txt`.
2. Load the model session **once** in `Initialize(lmflow::Context& ctx)` (e.g., passing the model file path via `options` or a pre-loaded handle via `SidePacket`). Because `onResume()` calls `lmflow_graph_reset()` instead of rebuilding the graph, the loaded model session stays warm across screen rotations and background/foreground transitions.
3. Keep the existing `GetContract()` (`LMFLOW_TYPE_BUFFER` → `LMFLOW_TYPE_STR` + `LMFLOW_TYPE_BUFFER`) so `vision_pipeline.yaml`, `VisionEngine`, JNI, and `VisionOverlayView` require zero structural changes — draw bounding boxes / segmentation masks directly into the pooled `edge_rgba` buffer and emit detections in `metrics_json`.
