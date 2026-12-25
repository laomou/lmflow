# Platform & Backend Support Tiers

LMFlow uses an explicit **Tier 1 / Tier 2** support model so users know what is tested and packaged for production today, and contributors know where new demos, packaging, and hardware qualification are most valuable.

## Tier Definitions

- **Tier 1 (Primary):** Full CI execution coverage, first-class documentation, flagship demos, release artifacts (where applicable), and prompt regression fixes.
- **Tier 2 (Community / CI Baseline):** Existing CI build and core/contract regressions are kept green so the platform or backend does not bit-rot; deeper packaging, hardware qualification, and real-device demos are tracked as `help wanted` community contributions.

---

## Platforms & Distribution Artifacts

| Platform / Target | Tier | Release Artifacts | CI Verification Scope | Notes |
|---|---|---|---|---|
| **Linux x86_64** | **Tier 1** | crates.io `lmflow`, PyPI `pylmflow` wheels (Python 3.8–3.12), GitHub Release native SDK (`linux-x86_64`, `linux-x86_64-ffmpeg`) | Full Rust core + CLI, CMake static/shared SDK + `find_package` consumer, TSan (required), ASan/Miri (required), Python 3.8/3.11 + FFmpeg 7 isolation, OpenCV, Vulkan, OpenCL (POCL) | Primary development and benchmark target |
| **Linux aarch64** | **Tier 1** | PyPI `pylmflow` `manylinux_2_28_aarch64` wheels (Python 3.8–3.12), GitHub Release native SDK (`linux-aarch64`, `linux-aarch64-ffmpeg`) | Release workflow natively builds and smoke-tests `ubuntu-24.04-arm` SDK + CLI + FFmpeg plugins and `manylinux_2_28_aarch64` wheels | Edge Linux / ARM SBC native target (Jetson / Raspberry Pi / RK3588) |
| **macOS arm64** | **Tier 1** | PyPI `pylmflow` wheels (Python 3.9–3.12), GitHub Release native SDK (`macos-arm64`, `macos-arm64-ffmpeg`) | Scheduled `macos-ci.yml`: native macOS Rust core tests, CLI + plugin integration, macOS FFmpeg runtime isolation test | Apple Silicon primary desktop target (`cp38-macosx_*` skipped because CPython 3.8 predates Apple Silicon); Apple checks run after `main` merges/nightly rather than on PRs to avoid shared-runner contention |
| **Android (arm64-v8a)** | **Tier 1** | GitHub Release static SDK (`android-arm64`, API 21) + **Prefab AAR (`lmflow-android-*.aar` & Maven repo zip, minSdk 24, Kotlin + C/C++ Prefab `stl: none`, 16 KB aligned)** | NDK cross-compile of static core + C++ kernels (API 21), Prefab AAR build + ELF/16 KB/symbol-hygiene check + 1-line Prefab consumer APK (`c++_shared` & `c++_static`), CameraX JNI bridge (`camerax_vision`, API 24), Vulkan adapter link check (API 31), plus `lmflow-ai/lmflow-ncnn` YOLOv8n APK CI | Graduated to Tier 1 for `v0.8.0` and shipped with first-class Prefab AAR + Kotlin SDK (`lmflow/android`); verified on physical `arm64-v8a` hardware (Prefab `smoke-app` in both `c++_shared` and `c++_static` modes, Vulkan/OpenCL, `lmflow-whisper`, `lmflow-ncnn`, CameraX, 30 FPS YOLOv8n APK); CI runners remain compile/APK-build only |
| **Windows x64 (MSVC)** | **Tier 1 (SDK & Wheels)** | PyPI `pylmflow` `win_amd64` wheels (Python 3.8–3.12), GitHub Release native SDK zips (`windows-x86_64`, `windows-x86_64-ffmpeg`) | MSVC C/C++ header checks, Debug & Release CMake SDK + static/shared `find_package` consumer, private-DLL plugin loader fixture, FFmpeg 7.x CLI plugins + CTest media round trips, Python wheel build + runtime FFmpeg DLL loader verification (absent graceful import, `LMFLOW_FFMPEG_LIBRARY_DIR`, `PATH`, `os.add_dll_directory`), release workflow CLI + wheel smoke checks | Hardware capture device tests remain `help wanted` |
| **iOS (arm64)** | **Tier 2** | GitHub Release static SDK (`ios-arm64`) + **`CLmFlow.xcframework.zip` (`ios-arm64`, `ios-arm64-simulator`, `macos-arm64`) & SwiftPM package (`LmFlow`)** | Cross-compile of iOS/iOS-Simulator/macOS slices, `CLmFlow.xcframework` packaging & symbol-hygiene check, `swift test` on macOS, `swiftc` verification of `LmFlow` & `avfoundation_vision` against `ios-arm64` and `ios-arm64-simulator`, plus portable `avfoundation_vision` C++ core tests on Linux & macOS | First-class XCFramework + SwiftPM (`lmflow/apple`) with zero-copy `Packet(adoptingBuffer:...)` and bundled `PrivacyInfo.xcprivacy`, plus real-device AVFoundation + CoreVideo + SwiftUI vision demo (`lmflow/examples/ios/avfoundation_vision`); physical iPhone/iPad qualification runs remain tracked in [#534](https://github.com/lmflow-ai/lmflow/issues/534) |
| **HarmonyOS / OpenHarmony** | **Tier 2** | Source build | Shares Linux Rust target codepath (`target_os = "linux"`); portable `camerax_vision` native core synthetic tests run in CI (`sdk · build + test`); no HarmonyOS SDK on CI runners | NAPI examples in `lmflow/examples/harmonyos/hello_world` and `lmflow/examples/harmonyos/camerax_vision` (CameraKit + `OH_ImageReceiverNative` + NAPI + ArkTS, verified via `arm64-v8a` NDK cross-compile); physical HarmonyOS device qualification remains tracked in [#534](https://github.com/lmflow-ai/lmflow/issues/534) |
| **Web / WebAssembly (`wasm32-unknown-unknown`)** | **Tier 2** | Source build (`lmflow/web` / `@lmflow/web`) | Local `cargo check/clippy --target wasm32-unknown-unknown`, `wasm-bindgen` + `wasm-opt` build, and Node.js v22 ESM + `worker_threads` SDK tests; no browser CI runner yet | Pure-Rust core via `DelegatingExecutor` + `web-time` clock (zero new built-in Rust business kernels); dynamic JS kernels, zero-copy linear memory views, Dedicated Web Worker driver, `getUserMedia`/`VideoFrame` adapters, async ORT Web / WebGPU bridge; interactive demo in `lmflow/examples/web/browser_demo`; browser CI & npm publishing are `help wanted` |

---

## Optional Plugins & Compute Adapters

| Component | Tier | Enable Flag / Delivery | CI Verification Boundary | Known Limitations / Opportunities |
|---|---|---|---|---|
| **Bundled Base & Image Kernels** | **Tier 1** | Default runtime plugin (`liblmflow_cpp_plugin`) | Full CTest + CLI plugin + Python test suites on Linux, macOS (scheduled `macos-ci.yml`), Windows | Core built-in C++ kernel set |
| **FFmpeg Media Plugins** | **Tier 1 (Linux/macOS)** · **Tier 2 (Windows)** | `-DLMFLOW_BUILD_FFMPEG_PLUGINS=ON` (optional runtime plugin; wheels never redistribute FFmpeg binaries) | Linux FFmpeg 7.x build plus scheduled `macos-ci.yml` runtime isolation; allocator/constructor/loader-cache regressions and audio/video graph round trips; Windows MSVC CLI + Python runtime DLL loader (absent + present round trips) | No physical camera/microphone capture devices in CI; prebuilt Windows release packaging is Tier 2 |
| **OpenCV Adapter** | **Tier 1** | `-DLMFLOW_BUILD_OPENCV_ADAPTER=ON` | C++ adapter tests, installed `find_package` consumer, Python NumPy -> C++ OpenCV zero-copy proof | First-class vision bridge |
| **Vulkan Adapter** | **Tier 1 (Linux & Android arm64-v8a)** | `-DLMFLOW_BUILD_VULKAN_ADAPTER=ON` | Linux Vulkan adapter + shader/cache/failure tests, installed consumer, Android API 31 cross-link check; Android mobile GPU runtime verified on physical hardware ([#534](https://github.com/lmflow-ai/lmflow/issues/534)) | CI runners lack physical GPUs; software Vulkan is not physical GPU driver qualification |
| **OpenCL Adapter** | **Tier 2** | `-DLMFLOW_BUILD_OPENCL_ADAPTER=ON` | Linux POCL CPU ICD full adapter suite (`^lmflow_opencl_`: bridge, pool, resize, affine, color convert, Gaussian blur, tensor, chain, failure) + no-device check + installed consumer | POCL CPU ICD is not physical GPU qualification; desktop GPU qualification remains tracked in [#534](https://github.com/lmflow-ai/lmflow/issues/534) |
| **In-Repo Domain Plugins (`plugins/`)** | **Tier 1 (Linux/macOS)** · **Tier 2 (Windows)** | Standalone CMake projects (`plugins/lmflow-jsonl`, `plugins/lmflow-image`, `plugins/lmflow-rtsp`, `plugins/lmflow-record`, `plugins/lmflow-realtime-sinks`) built against installed SDK | Linux & macOS CI build and run every `plugins/*/` CTest suite against the installed SDK | Built from source against installed SDK; out-of-tree plugin template lives in `lmflow-ai/lmflow-plugin-template` |

---

## Verification Discipline

LMFlow separates what CI proves from what requires real hardware:

- **Compile/link/APK-build only** (Android/iOS SDKs, Android Vulkan API 31, Android YOLOv8n APK CI) verifies cross-compilation, exported symbols, and packaging, not on-device execution; physical-device qualification reports are recorded separately in [#534](https://github.com/lmflow-ai/lmflow/issues/534).
- **Software ICD / headless runners** (POCL OpenCL, software Vulkan, synthetic FFmpeg streams) verify API contracts, memory/resource lifecycle, and failure handling, not physical GPU or capture-device driver behavior.
- **Skipped optional tests** are reported explicitly as skipped, never as passes.

---

## Contributing to Tier 2 Areas

Want to help expand Windows FFmpeg packaging, OpenCL ops/hardware verification, or iOS/HarmonyOS real-camera demos?

1. Open a [Tier 2 Platform / Backend Contribution](https://github.com/lmflow-ai/lmflow/issues/new?template=tier2_contribution.yml) issue to align on scope and verification hardware.
2. Follow [`CONTRIBUTING.md`](../CONTRIBUTING.md) for local build and PR requirements.
