# LMFlow HarmonyOS CameraKit Real-Time Vision Demo

A self-contained **HarmonyOS Stage-model (API 12+)** application demonstrating real-time on-device computer vision with **CameraKit NDK + `OH_ImageReceiverNative` + NAPI + LMFlow native C++/Rust SDK** — the HarmonyOS counterpart to [`lmflow/examples/android/camerax_vision`](../../android/camerax_vision/README.md).

> **Zero changes to Core ABI v6 or Plugin ABI v3**: this demo consumes only the public LMFlow C/C++ SDK (`lmflow/flow.h`, `lmflow/flow.hpp`, `lmflow/flow_platform_log.hpp`).

---

## Architecture

```text
HarmonyOS CameraKit CaptureSession (Native C++ — CameraSession)
  ├─ PreviewOutput #1 ──► ArkTS <XComponent> (live camera preview surface)
  └─ PreviewOutput #2 ──► OH_ImageReceiverNative (BufferQueue capacity = 6)
        └─ OnImageAvailable() [native C++ callback — NEVER crosses NAPI]
              ├─ OH_ImageReceiverNative_ReadLatestImage()
              ├─ OH_NativeBuffer_Map()
              └─ VisionEngine::TrySubmitYuv420Sp / TrySubmitRgbaZeroCopy
                    ├─ Zero-copy path (default):
                    │    adopts Y-plane [H, W] U8 (YUV_420_SP) or [H, W, 4] U8 (RGBA_8888)
                    │    via lmflow_packet_adopt_buffer() with single-owner release callback
                    │    (OH_NativeBuffer_Unmap + OH_ImageNative_Release on last Packet drop)
                    └─ Optional NV21/NV12 → RGBA conversion path (selectable live in UI)
                          │
                          ▼
              LMFlow Graph (entry/src/main/resources/rawfile/vision_pipeline.yaml)
                input_port: frame (non-blocking lmflow_input_try_send, drop-newest)
                  └─► preprocess (built-in ResizeKernel, live width/height options)
                        └─► analyze (CameraVisionKernel: Sobel edges / temporal motion /
                                     luma / passthrough + ROI box, live options)
                              ├─► overlay (Poller LATEST_ONLY → RGBA [H, W, 4] U8)
                              └─► telemetry (Poller LATEST_ONLY → JSON metrics)
                                    │
                                    ▼
              NAPI Bridge (liblmflow_camerax_vision.so — low-rate control & polling only)
                ├─ initPipeline / startCamera / stopCamera / pausePipeline / resumePipeline / shutdown
                ├─ updateVisionOptions / updateResizeDimensions / setYuvPolicy / getNodeOptionsJson
                ├─ pollMetrics() → compact HUD snapshot
                └─ pollOverlayFrameInto(reusableArrayBuffer, lastSeq) → zero-JS-allocation copy
                      │
                      ▼
              ArkTS Stage UI (EntryAbility + Index.ets)
                ├─ Runtime ohos.permission.CAMERA request + synthetic-feed fallback
                ├─ Reusable image.PixelMap (writeBufferToPixelsSync in-place, reallocated only on resize)
                ├─ Single-layer <Canvas> drawing overlay PixelMap + ROI bounding box
                └─ Live controls: mode, edge/motion thresholds, alpha, resize preset, YUV policy, pause/resume
```

### Key Design Properties

- **No camera frames cross NAPI**: `CameraSession` runs `OH_ImageReceiverNative_On` purely in native C++. ArkTS only issues low-rate control calls and polls the latest processed overlay + HUD metrics at UI refresh rate (~30 Hz).
- **Single-owner `OH_ImageNative` lease**: every zero-copy camera frame transfers ownership of `OH_NativeBuffer_Map` + `OH_ImageNative*` into a `FrameLease` attached to `lmflow_packet_adopt_buffer`. Whether the frame is accepted, dropped by `try_send` backpressure, or rejected on shutdown, `OH_NativeBuffer_Unmap` and `OH_ImageNative_Release` execute **exact-once**.
- **Real-device `YUV_420_SP` zero-copy support**: HarmonyOS CameraKit preview profiles predominantly output `CAMERA_FORMAT_YUV_420_SP` (NV21/NV12) rather than `RGBA_8888`. Because LMFlow's built-in `ResizeKernel` natively accepts 2D `[H, W]` U8 buffers with arbitrary positive row strides, the default `zero_copy_luma` policy adopts the Y plane directly with zero copy and zero color-conversion overhead. Users can also toggle `YUV: NV21→RGBA` live in the UI when RGBA input is desired.
- **Zero-downtime live tuning**: switching vision mode (`edges` / `motion` / `luma` / `passthrough`), adjusting Sobel/motion/alpha sliders, or changing resize presets (`160×120`, `320×240`, `480×360`) calls `Graph::update_node_options_ex` on the running graph without stopping the camera or dropping the graph.
- **Lifecycle safety**: backgrounding the ability or pressing Pause stops CameraKit and invokes `Graph::reset()` to drain all in-flight packets and return every `OH_ImageNative` buffer cleanly before releasing the camera.

---

## Project Layout

```text
lmflow/examples/harmonyos/camerax_vision/
├── scripts/
│   └── build_ohos_sdk.sh                 # Cross-builds static LMFlow SDK for HarmonyOS arm64-v8a / x86_64
├── build-profile.json5                   # DevEco Studio 5.x Stage-model project config (API 12+)
├── oh-package.json5
├── hvigorfile.ts
├── hvigor/hvigor-config.json5
├── AppScope/                             # Bundle identity & app resources
└── entry/
    ├── build-profile.json5               # External CMake build (arm64-v8a, OHOS_STL=c++_shared)
    ├── oh-package.json5                  # Links liblmflow_camerax_vision.so type declarations
    └── src/main/
        ├── module.json5                  # EntryAbility + ohos.permission.CAMERA declaration
        ├── resources/rawfile/
        │   └── vision_pipeline.yaml      # LMFlow graph definition (bundled as rawfile)
        ├── cpp/
        │   ├── CMakeLists.txt            # Dual-mode: OHOS NAPI .so + Linux/macOS host bench/test
        │   ├── frame_adapter.{hpp,cc}    # Zero-copy Y/RGBA adoption, NV21/NV12→RGBA fallback, FrameLease
        │   ├── vision_kernel.{hpp,cc}    # CameraVisionKernel (Sobel, motion, luma, passthrough, ROI)
        │   ├── vision_engine.{hpp,cc}    # Portable LMFlow Graph + Poller + Live Options controller
        │   ├── camera_session.{hpp,cc}   # HarmonyOS CameraKit + OH_ImageReceiverNative hot loop (OHOS only)
        │   ├── napi_bridge.cc            # Low-rate NAPI exports (OHOS only)
        │   ├── native_bench.cc           # Host synthetic unit test + latency benchmark (non-OHOS)
        │   └── types/liblmflow_camerax_vision/
        │       └── index.d.ts            # TypeScript declarations for all 13 NAPI functions
        └── ets/
            ├── entryability/EntryAbility.ets
            ├── model/VisionPipelineController.ets
            └── pages/Index.ets
```

---

## Prerequisites

### 1. Host Synthetic Test & Benchmark (Linux / macOS — no HarmonyOS SDK required)

- Standard LMFlow build toolchain (Rust stable, CMake >= 3.20, C++17 compiler)

### 2. HarmonyOS `arm64-v8a` Cross-Compilation & DevEco Studio HAP Build

- **OpenHarmony / HarmonyOS Native SDK (API 12+)** — bundled inside DevEco Studio (`sdk/default/openharmony/native`) or standalone OpenHarmony 5.x SDK (`OHOS_NATIVE_HOME`)
- **Rust target**:
  ```bash
  rustup target add aarch64-unknown-linux-ohos
  ```
  *(Supported on current stable `rustc`; no nightly toolchain or `-Z build-std` required.)*
- **DevEco Studio 5.0+** (to assemble, sign, and deploy the `.hap` onto a HarmonyOS device)

---

## Build & Run

### Step 1: Run Portable Host Synthetic Tests & Benchmark

First build and install the host LMFlow static SDK, then build and run `lmflow_harmonyos_vision_bench`:

```bash
# From the repository root
cmake -B build-host-sdk -DCMAKE_BUILD_TYPE=Release \
  -DLMFLOW_BUILD_CLI=OFF -DLMFLOW_BUILD_TESTS=OFF -DLMFLOW_BUILD_ADAPTERS=OFF
cmake --build build-host-sdk --parallel
cmake --install build-host-sdk --prefix /tmp/lmflow-host-sdk

cmake -S lmflow/examples/harmonyos/camerax_vision/entry/src/main/cpp \
  -B /tmp/build-harmonyos-host \
  -DCMAKE_BUILD_TYPE=Release \
  -DLMFLOW_SDK_DIR=/tmp/lmflow-host-sdk \
  -DLMFLOW_BUILD_NATIVE_BENCH=ON
cmake --build /tmp/build-harmonyos-host --parallel

# Run full synthetic verification suite (YUV zero-copy, NV21→RGBA fallback, RGBA zero-copy,
# lease-balance checks, backpressure drops, live options, live resize, pause/resume reset):
/tmp/build-harmonyos-host/lmflow_harmonyos_vision_bench \
  --yaml lmflow/examples/harmonyos/camerax_vision/entry/src/main/resources/rawfile/vision_pipeline.yaml \
  --test

# Run throughput & latency benchmark (640x480 YUV_420_SP zero-copy Y-plane):
/tmp/build-harmonyos-host/lmflow_harmonyos_vision_bench \
  --yaml lmflow/examples/harmonyos/camerax_vision/entry/src/main/resources/rawfile/vision_pipeline.yaml \
  --benchmark --frames 300 --width 640 --height 480 --mode edges --yuv-policy zero_copy_luma
```

### Step 2: Cross-Build LMFlow Static SDK for HarmonyOS (`arm64-v8a`)

```bash
export OHOS_NATIVE_HOME=/path/to/ohos-sdk/native   # contains llvm/, sysroot/, build/cmake/ohos.toolchain.cmake
./lmflow/examples/harmonyos/camerax_vision/scripts/build_ohos_sdk.sh --abi arm64-v8a
```

This installs `liblmflow_core.a`, `liblmflow_kernels.a`, headers, and `lmflowConfig.cmake` into:
`lmflow/examples/harmonyos/camerax_vision/entry/libs/lmflow-sdk/arm64-v8a/` (auto-discovered by `entry/src/main/cpp/CMakeLists.txt`).

### Step 3: Cross-Compile `liblmflow_camerax_vision.so` Directly (Headless CLI) or Open in DevEco Studio

**Headless NDK cross-compile check (no DevEco IDE needed):**

```bash
"${OHOS_NATIVE_HOME}/build-tools/cmake/bin/cmake" \
  -S lmflow/examples/harmonyos/camerax_vision/entry/src/main/cpp \
  -B /tmp/build-harmonyos-napi \
  -G Ninja \
  -DCMAKE_MAKE_PROGRAM="${OHOS_NATIVE_HOME}/build-tools/cmake/bin/ninja" \
  -DCMAKE_TOOLCHAIN_FILE="${OHOS_NATIVE_HOME}/build/cmake/ohos.toolchain.cmake" \
  -DOHOS_ARCH=arm64-v8a \
  -DOHOS_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release

"${OHOS_NATIVE_HOME}/build-tools/cmake/bin/cmake" --build /tmp/build-harmonyos-napi --parallel
```

**DevEco Studio HAP build & deploy:**

1. Open `lmflow/examples/harmonyos/camerax_vision` in **DevEco Studio 5.0+**.
2. Configure signing in **File → Project Structure → Signing Configs** for your target device.
3. Connect a HarmonyOS `arm64-v8a` device (`hdc list targets`) and click **Run `entry`**.
4. Grant the camera permission prompt (or tap **Synthetic Feed** to exercise the native pipeline without a physical camera).

---

## Verification Scope & Honesty (Tier-2 Platform)

Per [`docs/support-tiers.md`](../../../../docs/support-tiers.md), HarmonyOS is a **Tier-2** platform. Verification is split explicitly between what is automated/reproducible headless and what requires physical hardware:

| Verification Layer | Status | Scope & Notes |
|---|---|---|
| **Host portable vision core (`lmflow_harmonyos_vision_bench --test`)** | **Verified in CI (`sdk · build + test`) & locally (Release + ASan/UBSan)** | Proves YUV420_SP zero-copy Y-plane adoption, NV21/NV12→RGBA fallback, RGBA zero-copy, exact-once `LMFlowBuffer` release callback (`active_leases == 0`), backpressure drop accounting, zero-downtime live options (`analyze` + `preprocess`), and `Graph::reset()` pause/resume. |
| **HarmonyOS `arm64-v8a` static SDK + NAPI `.so` cross-compile** | **Verified locally against OpenHarmony 5.1.0 Native SDK (API 18, LLVM clang 15 + stable `rustc` `aarch64-unknown-linux-ohos`)** | Proves `liblmflow_core.a`, `liblmflow_kernels.a`, and `liblmflow_camerax_vision.so` compile and link cleanly with `-Wl,--no-undefined -Wl,--fatal-warnings`, link only official OHOS NDK libs (`libace_napi.z.so`, `libhilog_ndk.z.so`, `libohcamera.so`, `libohimage.so`, `libimage_receiver.so`, `libnative_buffer.so`, `libc++_shared.so`, `libc.so`), and retain `RegisterLmflowCameraVisionModule`, `CameraVisionKernel`, and `ResizeKernel`. GitHub CI runners do not install the OHOS SDK. |
| **DevEco Studio HAP assembly & physical HarmonyOS device camera run** | **Not yet run on physical hardware (tracked in [#534](https://github.com/lmflow-ai/lmflow/issues/534))** | Requires DevEco Studio signing and a physical HarmonyOS `arm64-v8a` device attached via `hdc`. Contributions with real-device CameraKit telemetry / screenshots are welcome on [#534](https://github.com/lmflow-ai/lmflow/issues/534). |
