# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Three artifacts ship from one version number: the `lmflow` crate on crates.io, the
`pylmflow` wheel on PyPI (imported as `lmflow`), and the per-platform native SDK attached
to each GitHub Release.

## [Unreleased]

### Added

- **Web / WebAssembly SDK (`lmflow/web` / `@lmflow/web`) & `lmflow/core` `wasm32` Clock Support:**
  - Added target-gated `web-time` monotonic `Instant` support (`lmflow/core/src/time.rs`) so `lmflow/core` compiles and runs on `wasm32-unknown-unknown` without panicking and with zero impact on native targets.
  - Added pure-Rust WASM bindings and ESM/TypeScript Web SDK (`lmflow/web`, `@lmflow/web`) exposing the LMFlow graph engine with zero new built-in Rust business kernels: dynamic JS kernel registration (`registerKernel`) with scoped RAII handle safety, zero-copy WASM linear memory views and CoW in-place mutation (`WasmLinearBuffer`, `viewPacket*`, `withMutablePacketView`), Dedicated Web Worker / Node `worker_threads` async driver with `Transferable ArrayBuffer` support (`WorkerGraphClient`), browser `getUserMedia` / `VideoFrame` / Canvas adapters (`CameraStream`, `videoFrameToPacket`, `renderPacketToCanvas`), and async ONNX Runtime Web / WebGPU stage bridging (`AsyncStagePipeline`, `createOnnxStage`, `createWebGpuStage`).
  - Added an interactive pure-JS browser demo (`lmflow/examples/web/browser_demo`) and Tier 2 Web/WASM platform documentation in `docs/support-tiers.md`.

## [0.10.0] — 2026-12-24

Full-Platform Distribution, Live Control UI, End-to-End GPU Zero-Copy, Full-Duplex Multimodal Runtime, Python DLPack, Deterministic Replay & Out-of-the-Box Mobile / RTSP / Voice Demos built on **Core ABI v6** (`LMFLOW_ABI_VERSION == 6`) and **Plugin ABI v3** (`LMFLOW_KERNEL_PLUGIN_ABI_VERSION == 3`) with **zero ABI breaking changes** relative to `v0.5.0`–`v0.9.0`.

### Added

- **Opt-In Live Control Panel (`lmflow run --ui-control`) (#611, closes #602):**
  - Keeps `--ui` strictly read-only (`405`) by default and adds loopback-scoped `--ui-control` (with optional `--ui-control-token`) exposing `GET/POST /api/nodes/<name>/options` plus an embedded node/route live options editor with atomic rollback diagnostics.
- **Vulkan Zero-Copy `Image::Borrow` & Real-Silicon GPU Benchmarks (#613, closes #603):**
  - Implemented true zero-copy `VulkanAdapter` `Image::Borrow` external-memory import with real-silicon probing and repeatable GPU zero-copy benchmarks (`docs/benchmarks/gpu-zero-copy.md`, up to 56.9% end-to-end latency reduction).
- **Linux `aarch64` & Windows `x64` Prebuilt Distribution (#614, #620, #623, closes #604):**
  - Extended `release.yml` to build and publish `linux-aarch64` (`manylinux_2_28_aarch64`) and `windows-x86_64` (`win_amd64`) Python wheels and prebuilt native SDK archives alongside `linux-x86_64` and `macos-arm64`.
  - Indexed all 5 official companion plugins (`lmflow-onnx`, `lmflow-ncnn`, `lmflow-whisper`, `lmflow-llama`, `lmflow-tts`) in `docs/web/plugins.json` with 4-platform prebuilt binaries (`linux-x86_64`, `linux-aarch64`, `macos-arm64`, `windows-x86_64`).
- **One-Line Installers & Official Distribution Channels (#615, #630, closes #605):**
  - Added SHA-256 verified installers (`scripts/install.sh`, `scripts/install.ps1`, published on GitHub Pages), symlinked CLI plugin discovery, and published official [`lmflow-ai/homebrew-tap`](https://github.com/lmflow-ai/homebrew-tap) and [`lmflow-ai/lmflow-apple`](https://github.com/lmflow-ai/lmflow-apple) distribution repositories (`docs/installation.md`).
- **Python Zero-Copy DLPack v0.8 / v1.0 Interop (#616, closes #608):**
  - Added zero-copy `__dlpack__` / `__dlpack_device__` and `Buffer.from_dlpack()` interoperability for `LMFlowBuffer` and `LMFlowGpuBuffer` across PyTorch, JAX, CuPy, and NumPy.
- **Deterministic Recording, Replay & Golden Diffs (#617, closes #607):**
  - Added `plugins/lmflow-record` (`PacketRecorder`, `PacketReplayer`, `lmflow-record-diff`) and additive `lmflow_packet_from_custom` C ABI support for reproducible offline pipeline verification.
- **Mid-Stream Barge-In, Realtime Sinks & Flagship Voice Assistant Demo (#618, #632, closes #606):**
  - Added cooperative mid-stream barge-in support in the Rust core scheduler so live option updates interrupt active `continue_streaming()` generations cleanly with zero graph restart.
  - Added `plugins/lmflow-realtime-sinks`, the flagship single-YAML **See + Hear + Think + Speak** multimodal voice assistant demo (`lmflow/examples/voice_assistant`, `docs/demos/voice-assistant.md`), a zero-model Tier-1 quickstart graph (`voice_assistant_quickstart.yaml`), and `run_demo.py` preflight/launcher helpers.
- **Out-of-the-Box RTSP Starter Kit (#632):**
  - Added `lmflow/examples/rtsp` featuring a zero-dependency RFC 2326/3550/6184 H.264 mock RTSP server (`mock_rtsp_server.py`, with an embedded valid H.264 Annex-B IDR fallback), ingest/decode-preview/record/replay YAML pipelines, a live control CLI helper (`live_control.py`), and `run_demo.py --check/--smoke`.
- **iOS AVFoundation Real-Time Vision Demo & Zero-Copy Swift `Packet(adoptingBuffer:)` (#631):**
  - Added additive zero-copy `Packet(adoptingBuffer:dtype:shape:strides:readOnly:timestamp:onRelease:)` in `lmflow/apple` backed by `lmflow_packet_adopt_buffer`.
  - Added a self-contained iOS AVFoundation + CoreVideo + SwiftUI real-time vision demo (`lmflow/examples/ios/avfoundation_vision`) with strided zero-copy luma/BGRA ingestion, bounded backpressure, live `ResizeKernel` / mode updates, and Linux + macOS/iOS CI verification.
- **HarmonyOS CameraKit Real-Time Vision Demo (#627, closes #625):**
  - Added self-contained DevEco Stage-model demo (`lmflow/examples/harmonyos/camerax_vision`) with native C++ CameraKit + `OH_ImageReceiverNative` zero-copy `LMFlowBuffer` ingestion, bounded backpressure, NAPI bridge, ArkTS UI, and host synthetic test suite.
- **4-GPU Hardware Qualification, Fuzz Corpora & Calibrated Benchmark Gating (#622, Refs #534):**
  - Published physical 4-GPU qualification results in `docs/qualification-report.md` (49/49 tests across NVIDIA RTX 5080, Adreno 840, Mali-G625 MC2, and Mali-G610 MC2).
  - Added malformed YAML (`config_fuzz_corpus.rs`) and FFmpeg (`ffmpeg_fuzz_corpus_test.cc`) fuzz corpora, plus noise-calibrated regression gating in `lmflow/benchmarks/compare_reports.py`.

### Changed

- **Isolated Apple CI Capacity:** Moved macOS/iOS native and FFmpeg checks from PR CI into `.github/workflows/macos-ci.yml`, triggered on `main` pushes, nightly, and manual dispatch so scarce shared Apple runners no longer block otherwise-green Linux/Windows PRs. Release packaging jobs remain unchanged.
- **Required Safety Gate (#624):** Promoted `safety · asan/miri (required)` to a required CI branch-protection gate on `main` alongside TSan.
- **CI Caching (#619):** Added GitHub Actions caching for FFmpeg 7.x build prefixes, Gradle dependencies, Homebrew downloads, and `docs.yml`.
- **License, Package Metadata, Documentation Portal & Skills Polish (#628, #629):** Replaced the root `LICENSE` notice header with the full canonical Apache-2.0 text for clean GitHub license detection; updated `pyproject.toml` description/keywords and `lmflow/core/README.md`; expanded the GitHub Pages portal (`docs/web/build.py`) to render Install, Plugins, Control Plane, GPU Zero-Copy, Voice Assistant, and Hardware Qualification guides directly; focused documentation positioning on LMFlow's target domains; updated `.agents/skills/` through `v0.10.0`.

## [0.9.0] — 2026-12-23

Runtime Control Plane, Cross-Plugin GPU Zero-Copy & First-Class Mobile SDK release built on **Core ABI v6** (`LMFLOW_ABI_VERSION == 6`) and **Plugin ABI v3** (`LMFLOW_KERNEL_PLUGIN_ABI_VERSION == 3`) with **zero ABI breaking changes** relative to `v0.5.0`–`v0.8.0`. All new control-plane, dynamic plugin loader, and GPU buffer interfaces are strictly additive; existing plugins compiled against `v0.5.x`–`v0.8.x` headers load unmodified into `v0.9.0` CLI, Python, C/C++, Android, and Apple hosts.

### Added

- **Cross-Plugin Zero-Copy `LMFlowGpuBuffer` ABI Contract (#594):**
  - Added header-only C/C++ GPU handle interchange contract (`lmflow/gpu_buffer.h`, `lmflow/gpu_buffer.hpp`, `lmflow.gpu.Buffer` custom packet type) supporting Vulkan `VkImage`/`VkBuffer`, Android `AHardwareBuffer`, Linux DMA-BUF, Apple `IOSurface`/`CVPixelBuffer`, OpenCL `cl_mem`, CUDA device pointers, and host-mapped UMA buffers with explicit synchronization (`sync_fd`, Vulkan timeline semaphores, and host-map sync callbacks).
  - Added zero-copy `VulkanAdapter` ↔ `LMFlowGpuBuffer` bridges, OpenCL adapter bridges, hardware-accelerated `VideoDecodeHw` FFmpeg plugin kernel, and Android CameraX `AHardwareBuffer` zero-copy path.
  - Documented the cross-plugin GPU zero-copy ownership and sync contract in `docs/gpu-buffer-contract.md`.
- **Zero-Downtime Runtime Control Plane (Live Node Options) (#597):**
  - Added live per-node and `type: block` stage option updates (`Graph::update_node_options`, `Graph::node_options_json`, `OptionsUpdateMode::MergePatch | Replace`, and timestamp-aligned `effective_ts` scheduling) across Rust core, Core ABI v6 (`lmflow_graph_update_node_options`, `lmflow_graph_update_node_options_ex`, `lmflow_graph_node_options_json`), C++ `flow.hpp`, `KernelRunner`, and Python (`Graph.update_node_options`, `Graph.node_options`, `KernelCtx.on_options_updated`).
  - Extended `LMFlowKernelPluginApi` strictly additively (appending `register_kernel_hooks` at offset 40, preserving v3 base compatibility) and introduced `LMFlowKernelHooks::on_options_updated` with transactional rollback on kernel rejection, monotonic option versions, and zero dropped frames.
  - Added live options support to built-in C++ kernels (`Scale`, `Clamp`, `Crop`, `Threshold`, `Gain`, `ColorConvert`), `type: route` nodes, Android CameraX demo, and `plugins/lmflow-rtsp`. Documented in `docs/runtime-control-plane.md`.
- **First-Class Mobile SDK Packaging & ABI Parity — Android Prefab AAR & Apple XCFramework (#586, #596, #600):**
  - **Android Prefab AAR + Kotlin SDK (`lmflow/android`, `scripts/build_android_aar.sh`):** Publishes `io.github.lmflow-ai:lmflow-android` (`arm64-v8a`, minSdk 24) bundling Kotlin bindings (`dev.lmflow.{LmFlow,Graph,Packet,Input,Poller,BufferData,OptionsUpdateMode,NodeOptions,PluginInfo}`), 26 built-in C++ kernels, live options (`Graph.updateNodeOptions`, `Graph.nodeOptions`), dynamic Plugin ABI v3 loading (`LmFlow.loadPlugin`, `LmFlow.verifyPlugin`, `LmFlow.resolvePluginPath` including Bionic `base.apk!/lib/<abi>/lib*.so` for `extractNativeLibs=false` 16 KB APKs), consumer ProGuard/R8 rules, and STL-agnostic Prefab C/C++ headers + `liblmflow.so` (`stl: "none"`, pure-C `lmflow_*` export map, 16 KB aligned). Verified end-to-end on physical `arm64-v8a` hardware in both `c++_shared` and `c++_static` modes.
  - **Apple `CLmFlow.xcframework` + SwiftPM (`lmflow/apple`, `scripts/build_apple_xcframework.sh`):** Packages `ios-arm64`, `ios-arm64-simulator`, and `macos-arm64` dynamic frameworks (`_lmflow_*` exported symbol hygiene, `PrivacyInfo.xcprivacy`, full C/C++ headers incl. `gpu_buffer.hpp`) with an idiomatic Swift wrapper (`import LmFlow`, incl. `Graph.updateNodeOptions`, `Graph.nodeOptions`, `LmFlow.loadPlugin`, `LmFlow.verifyPlugin`), `XCTest` suite, and release-ready SwiftPM bundle.
- **Unified C/C++ Core Dynamic Plugin Loader (#599):**
  - Consolidated Plugin ABI v3 / Core ABI v6 verification, TLS staging, atomic batch registration, and process-lifetime DSO hosting into Rust core (`lmflow/core/src/plugin_host.rs`) with zero new crate dependencies.
  - Added additive public C/C++ APIs (`lmflow_load_plugin`, `lmflow_load_plugin_ex`, `lmflow_verify_plugin`, `lmflow::LoadPlugin`, `lmflow::VerifyPlugin`) shared by CLI, Python, C++ SDK hosts, Android JNI, and Apple Swift.
- **Web Inspector Opt-In Live Control Panel (`lmflow run --ui-control`) (#602, #611):**
  - Added opt-in live node/block-stage options editing and route rule toggling directly in the zero-CDN embedded Web Inspector UI (`GET/POST /api/nodes/<name>/options`, Form / Route Builder / Raw JSON views, async kernel rollback diagnostics).
  - Enforced fail-closed security defaults: strict loopback-only `Origin` / DNS-rebinding guard, mandatory Bearer token (`--ui-control-token` / `LMFLOW_UI_CONTROL_TOKEN`) on non-loopback bind addresses, and constant-time token comparison.
- **Official Plugin Catalog Updates (#595):**
  - Indexed `lmflow-ai/lmflow-llama` and `lmflow-ai/lmflow-whisper` (`v0.7.1`) in `docs/web/plugins.json`.

### Changed

- **Core Internal Architecture Deepening (#598):**
  - Extracted shared transactional `on_options_updated` hook helper in `lmflow/core/src/invocation.rs`, encapsulated `NodeSched` state transitions in `lmflow/core/src/graph/node.rs`, and modularized `RouteRuntime` and `ContractProbe` out of `lmflow/core/src/kernel.rs`.
- **CI & Release macOS Runner Reliability:**
  - Pinned macOS CI and release jobs to `macos-15` across `.github/workflows/ci.yml` and `.github/workflows/release.yml` to avoid runner capacity timeouts on `macos-latest`.
- **Licensing Alignment (#593):**
  - Aligned repository `LICENSE` formatting with `lmflow-llama`.

## [0.8.0] — 2026-12-22

Multimodal Runtime & Zero-Friction Ecosystem release built on **Core ABI v6** (`LMFLOW_ABI_VERSION == 6`) and **Plugin ABI v3** (`LMFLOW_KERNEL_PLUGIN_ABI_VERSION == 3`) with **zero ABI breaking changes** relative to `v0.5.0`/`v0.5.1`/`v0.7.0`. All new C/C++/Python streaming hooks are strictly additive; existing plugins compiled against `v0.5.x`–`v0.7.x` headers load unmodified into `v0.8.0` CLI, Python, and SDK hosts.

### Added

- **Core Scheduler v2: Multimodal & Streaming Primitives (#579, #589):**
  - **Port-level `sticky_inputs`:** Orthogonal to `input_policy` (`sync` / `fixed_size` / `batch` / `sync_set`), giving a node a capacity-1 latest-value register that clones packets zero-copy (`Arc`) without clearing on read, never blocks readiness or graph termination (unless `require_initial: true`), and rejects feedback cycles at build time (use `back_edges` for cycles).
  - **Deadline-bounded micro-batching (`input_policy: { type: batch, size: N, max_wait_ms: M }`):** Reuses `ThreadPoolExecutor`'s delayed wake queue to flush partial batches anchored to the first queued tuple's arrival deadline; rejects `max_wait_ms > 0` on `DelegatingExecutor` at build time.
  - **Cooperative 1-to-N streaming continuation:** Strictly additive Core ABI v6 exports (`lmflow_ctx_request_continue`, `lmflow_runner_wants_continue`, `lmflow_runner_continue_process`, `lmflow_ctx_continue_streaming`), C++ `flow.hpp` (`Context::ContinueStreaming()`, `KernelRunner::wants_continue()` / `continue_process()`), and Python `KernelCtx.continue_streaming()` / `KernelRunner` bindings enabling low-TTFT token/chunk streaming with strictly monotonic output timestamps.
- **Prebuilt Official Plugin Releases & Static Catalog (#580):**
  - Published self-contained relocatable tarballs (`deps/` bundled via `$ORIGIN/deps` on Linux and `@loader_path/deps` + ad-hoc codesign on macOS, plus `SHA256SUMS.txt`) for `lmflow-ai/lmflow-onnx` (`v0.6.0`), `lmflow-ai/lmflow-ncnn` (`v0.1.0`, incl. `android-arm64` static archive), and `lmflow-ai/lmflow-whisper` (`v0.7.0`).
  - Published machine-readable `docs/web/plugins.json` served at `https://lmflow-ai.github.io/lmflow/plugins.json` and validated by `docs/web/build.py` and `.github/workflows/docs.yml`.
- **CLI Plugin Manager (`lmflow plugin`) (#581, #590):**
  - Added `lmflow plugin search | install | list | verify | remove` supporting official catalog names (`lmflow-onnx`, `lmflow-ncnn`, `lmflow-whisper`), direct `github:owner/repo@tag` installs via `SHA256SUMS.txt`, and local `.tar.gz`/`.zip` archives.
  - Mandatory fail-closed SHA-256 verification, tar/zip path-traversal & escaping-symlink guards, isolated subprocess ABI probing (Plugin ABI v3 / Core ABI v6), and atomic `$LMFLOW_PLUGIN_HOME/installed.json` persistence.
  - Deterministic zero-network plugin discovery (`<exe-dir>/kernels/` → `LMFLOW_KERNEL_PATH` → `$LMFLOW_PLUGIN_HOME/installed.json`; never scans CWD and never performs network I/O during `lmflow run`). Minimal synchronous pure-Rust crates added exclusively to `lmflow-cli` (`lmflow-core` remains zero-network).
- **Read-Only Live Web Inspector (`lmflow run --ui [addr]`) (#582, #591):**
  - Added pure-Rust `Graph::diagnostics_snapshot()` exposing per-node p50/p95/p99 latencies, CoW stats, input queue depths (`is_back_edge`/`is_sticky`), `type: route` per-rule counters, edge drops, and executor utilization without modifying Core ABI v6.
  - Added `lmflow run --ui [addr]` (default `127.0.0.1:8080`, zero-async stdlib `TcpListener`, single embedded zero-CDN HTML/SVG/JS live DAG inspector) serving strictly read-only `GET /`, `/api/snapshot`, `/api/trace`, and `/metrics` (Prometheus v0.0.4; write methods return `405 Method Not Allowed`).
- **`lmflow-ai/lmflow-llama` & Flagship "See + Hear + Think" Demo (#583):**
  - Published out-of-tree [`lmflow-ai/lmflow-llama`](https://github.com/lmflow-ai/lmflow-llama) wrapping `llama.cpp` (`LlamaGenerate` for GGUF text LLM + `mtmd` VLM via optional `mmproj_path`, cooperative low-TTFT token streaming, `Graph::reset()` weight reuse, `PromptTemplate`, `PromptSource`, `TextStreamSink`, sealed 3-symbol plugin export map, CPU/Metal/Vulkan, and Android `arm64-v8a` static build).
  - Delivered a reproducible single-YAML "See + Hear + Think" multimodal pipeline joining `lmflow-ncnn` (vision) + `lmflow-whisper` (Silero VAD + Whisper ASR) via `sticky_inputs` and `PromptTemplate` into streaming `LlamaGenerate`.
- **Android `arm64-v8a` Tier 1 Graduation (#584, #588):**
  - Promoted Android `arm64-v8a` to Tier 1 in `docs/support-tiers.md` and `ROADMAP.md`, backed by physical-device verification (Vulkan/OpenCL, `lmflow-whisper`, `lmflow-ncnn`, CameraX app, and 30 FPS Vulkan/CPU YOLOv8n APK in `lmflow-ai/lmflow-ncnn`) and CI `assembleDebug` APK verification.

### Changed

- **Documentation, Schema & Agent Skills:** Updated `docs/lmflow-config.schema.json`, `docs/kernel-plugins.md` (ABI commitment extended through `0.5.x`–`0.8.x`), `README.md`, `README.zh-CN.md`, the GitHub Pages portal (`docs/web/`), and `.agents/skills/{lmflow,lmflow-dev}/` for `sticky_inputs`, `Batch max_wait_ms`, `continue_streaming`, `lmflow plugin`, and `lmflow run --ui`.

## [0.7.0] — 2026-12-22

Feature and production-readiness release built directly on **Core ABI v6** (`LMFLOW_ABI_VERSION == 6`) and **Plugin ABI v3** (`LMFLOW_KERNEL_PLUGIN_ABI_VERSION == 3`) with **zero ABI breaking changes** relative to `v0.5.0`/`v0.5.1`. Both ABIs remain frozen (additive-only) across the `0.7.x` line; plugins compiled against `v0.5.x` headers load unmodified into `v0.7.x` CLI, Python, and SDK hosts. Note: `0.6.0` was intentionally skipped so the next release reflects the combined plugin ecosystem, operational hardening, and cross-platform milestones.

### Added

- **In-repo Plugin ABI v3 plugins (`plugins/`).** Added three self-contained C++17 plugins built and CTest-verified against the installed SDK on Linux and macOS:
  - `plugins/lmflow-jsonl/` — `JsonlSource` and `JsonlSink` streaming JSON Lines kernels with strict monotonic timestamps, RFC 3629 UTF-8 validation, and JSON output safety (#548, #569).
  - `plugins/lmflow-image/` — `ImageLetterbox` and `ImageToTensor` preprocessing kernels with metadata forwarding, BGR/RGB channel selection, and strict `mean`/`std` validation (#549, #570).
  - `plugins/lmflow-rtsp/` — zero-external-dependency `RtspSource` kernel implementing RFC 2326 RTSP 1.0 (TCP interleaved & UDP unicast, Basic & MD5 Digest auth), RFC 6184 H.264 Annex-B depacketization, wraparound-safe strictly monotonic timestamps across reconnects, cooperative `SourceYield` cancellation, and a bounded latest-frame YAML pipeline (#552, #573).
- **Prometheus exporter for live graph statistics.** Added `lmflow.metrics` (`PrometheusMetricsExporter`, `PrometheusMetricsServer`) and read-only Python stats snapshots (`Graph.node_count`, `Graph.node_input_port_count`, `Graph.node_stats`, `Graph.input_queue_stats`, `NodeStats`, `InputQueueStats`) to expose `/metrics` without touching scheduler hot paths (#553, #568).
- **OpenCL adapter image & tensor compute kernels.** Added GPU-resident `OclColorConvert`, `OclGaussianBlur`, and `OclToTensor` kernels to `lmflow::opencl_kernels` with `KernelRunner` CPU-parity tests and expanded the PoCL OpenCL CI job to execute the full adapter test suite (#555, #571).
- **Windows FFmpeg 7.x runtime plugins & MSVC CI verification.** Added a Win32 `LoadLibraryExW`/`GetProcAddress` runtime loader in `ffmpeg_runtime.cc` (`LMFLOW_FFMPEG_LIBRARY_DIR` → `PATH` → `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`), cross-platform `LMFLOW_FFMPEG_ROOT` CMake discovery, optional Windows Python FFmpeg plugins (`lmflow_ffmpeg_{audio,video}_plugin.dll`) with zero link-time FFmpeg dependencies, and end-to-end MSVC CLI + Python CI verification for both FFmpeg-present and FFmpeg-absent environments (#554, #572).
- **Android CameraX real-time zero-copy vision demo.** Added a self-contained Android Studio project (`lmflow/examples/android/camerax_vision/`) bridging CameraX `ImageProxy` planes into `LMFlowBuffer` over JNI without intermediate copies, plus NDK API 24 JNI cross-compile CI checks (#556, #567).
- **Single-host deployment reference & host health/readiness contract.** Added `deploy/single-host/` (hardened `ubuntu:24.04` Dockerfile, `systemd/lmflow.service` unit with `SIGINT` graceful stop and `RestartPreventExitStatus=2 130`, `scripts/validate.sh`, and smoke/restart/read-only examples) and documented the explicit split between static preflight (`lmflow check-config --json`) and embedded host runtime health (`Graph::state()`, `RunTermination`, `CleanupReport`) (#558, #559, #565).
- **Plugin trust boundary & provenance policy.** Documented Official / Community / Experimental provenance tiers, directory trust rules, and revocation procedures in `docs/kernel-plugins.md` (#557).
- **Release SHA-256 checksum manifest.** `.github/workflows/release.yml` now generates and uploads `SHA256SUMS.txt` alongside all native SDK tarballs and Python wheels (#566).
- **Zero-dependency documentation portal & README refresh.** Rebuilt the GitHub Pages site (`docs/web/`) with zero external build dependencies and refreshed `README.md`, `README.zh-CN.md`, and `docs/support-tiers.md` (#543, #561).

### Fixed

- **OpenCL `DispatchSpec::dtype` U8 sentinel handling.** Changed `DispatchSpec::dtype` default from `0` (which collided with `LMFLOW_DTYPE_U8 == 0`) to `-1` so explicit cast-to-U8 outputs are honored instead of silently inheriting the input dtype (#571).
- **Support-tier release artifact documentation.** Aligned `docs/support-tiers.md` with the actual release workflow matrix (Linux x86_64 wheels `cp38–cp312`, macOS arm64 wheels `cp39–cp312`, Linux aarch64 native SDK only) (#566).

### Distribution Artifacts & Known Limitations

- **Published artifacts:** `lmflow 0.7.0` on crates.io; `pylmflow 0.7.0` wheels on PyPI for Linux `manylinux_2_28_x86_64` (`cp38–cp312`) and macOS `arm64` (`cp39–cp312`, zero bundled FFmpeg binaries); 7 native SDK tarballs on GitHub Releases (`linux-x86_64`, `linux-x86_64-ffmpeg`, `linux-aarch64`, `macos-arm64`, `macos-arm64-ffmpeg`, `android-arm64`, `ios-arm64`) plus `SHA256SUMS.txt`.
- **Known boundaries:** No Linux `aarch64` or Windows prebuilt PyPI wheels/SDK tarballs yet (Windows x64 MSVC builds and FFmpeg runtime plugins are CI-verified from source). Android/iOS CI coverage is compile/link-only; physical GPU, camera, and mobile hardware qualification remains tracked in #534. The `lmflow` CLI does not serve a live HTTP health endpoint — use an embedded Rust/C++/Python host (such as `lmflow.metrics.PrometheusMetricsServer`) for HTTP liveness/readiness.

## [0.5.1] — 2026-12-21

Additive-only release on top of Core ABI v6 / Plugin ABI v3: closes the CLI/agent introspection and profiling loop and exports first-class out-of-tree C++ plugin SDK targets and Python plugin loading.

### Added

- **CLI profiling exports (`--trace` & `--diag-dot`).** `lmflow run` now accepts `--trace <path>` (Chrome Trace JSON) and `--diag-dot <path>` (diagnostic Graphviz DOT) and emits structured execution/diagnostics summary fields under `--json` (#536).
- **Static kernel contract probing (`lmflow kernels --contracts`).** Added read-only contract probing over `GetContract` callbacks (`KernelInstance::fill_contract`) and exposed port names, tags, payload types, and `required_side_packets` via `lmflow kernels --json --contracts` with zero ABI v6 breakage (#537).
- **Dual agent skills (`lmflow` + `lmflow-dev`).** Upgraded `.agents/skills/lmflow/` to use `--contracts` and `--trace`/`--diag-dot`, and added `.agents/skills/lmflow-dev/` covering Rust/C++/Python kernel authoring, `KernelRunner` tests, and Plugin ABI v3 packaging (#538).
- **Out-of-tree plugin CMake SDK targets and Python `load_plugin()`.** Exported `lmflow::plugin`, `lmflow_add_plugin()`, and `lmflow::cli` (`LMFLOW_CLI_EXECUTABLE`) from `lmflowConfig.cmake` (including Windows `lmflow_cli.lib` import library installation), and added `lmflow.load_plugin(path)` in Python with POSIX single-binary compatibility so one SDK-built plugin shared library runs unmodified in both `lmflow` CLI and Python hosts (#539).

## [0.5.0] — 2026-12-21

### Breaking changes

- **Core ABI v6 and Plugin ABI v3 lifecycle.** `LMFlowKernelVTable` now exclusively exposes the
  8-callback instance/run lifecycle
  (`create/get_contract/initialize/begin_run/process/end_run/shutdown/destroy`), replacing the legacy
  Open/Process/Close model across Rust, C, C++, Python, `Graph`, `KernelRunner`, manual `Block`,
  and all bundled kernels. Every plugin must export `lmflow_kernel_plugin_core_abi_version()`
  returning `6`; loaders reject missing or mismatched core/plugin ABI versions before registration
  or any kernel callback. Plugins built for earlier ABI versions must be rebuilt against `v0.5.0`
  headers.
- **Explicit stateless vs. stateful `create` contract.** A present C-vtable `create` callback must
  return a non-NULL instance pointer; returning NULL reports construction failure before any
  lifecycle callback or `destroy`. Stateless kernels must set `create = NULL`.
- **Process-lifetime atomic plugin loading.** Kernel and type registration callbacks must run
  synchronously on the registration entry point's calling thread before it returns. The CLI stages
  all discovered plugins as a single atomic batch while Python stages each plugin independently;
  both loaders retain opened shared libraries for the process lifetime and provide no unload API.

### Stability

- **0.5.x ABI stability commitment.** Core ABI v6 (`LMFLOW_ABI_VERSION == 6`) and Plugin ABI v3
  (`LMFLOW_KERNEL_PLUGIN_ABI_VERSION == 3`) are frozen as additive-only binary interfaces across
  the entire `0.5.x` series. Out-of-tree plugins built against `v0.5.0` headers run unmodified on
  subsequent `0.5.x` hosts; see [`docs/kernel-plugins.md`](docs/kernel-plugins.md).

### Added

- **Indexed batch input ownership.** Rust, C, C++, and Python now expose `take_input_at` /
  `forward_at` alongside `input_at`. Legacy `take_input` / `forward` operations explicitly address
  batch item zero instead of silently ignoring the batch; indexed take preserves the remaining item
  order and invalid indexed forward fails the callback instead of dropping data.
- **GPU shader cache lifecycle controls.** OpenCL and Vulkan adapters now expose cache statistics
  and explicit clear operations for long-lived hosts. Clearing serializes adapter dispatch, waits
  for queued work to finish, and releases compiled kernels/programs only after synchronization
  succeeds.
- **Project roadmap, contributor onboarding, and support tiers.** Added
  [`ROADMAP.md`](ROADMAP.md), [`CONTRIBUTING.md`](CONTRIBUTING.md),
  [`docs/support-tiers.md`](docs/support-tiers.md), GitHub issue/PR templates, the
  `v0.5.0` release audit disposition
  ([`docs/audits/2026-12-21-v0.5.0-release-audit-disposition.md`](docs/audits/2026-12-21-v0.5.0-release-audit-disposition.md)),
  and an updated `lmflow` agent skill aligned with current CLI/config contracts.

### Changed

- **Lifecycle reporting.** Run termination is immutable; `EndRun`/`Shutdown` failures are surfaced
  separately through JSON cleanup reports. Owning `Graph` destruction performs deterministic
  `Shutdown` even when caller-owned `Input`/`Poller` handles remain alive.

### Fixed

- **Core scheduler, lifecycle, and FFI hardening.**
  - Fixed premature `begin_normal_close()` in multi-source/multi-stage graphs, `Node::sync_align`
    queue/bound TOCTOU ordering, idle `ThreadPoolExecutor` close advancement, and
    `GraphOwner::teardown` / `GraphInner::shutdown` `EndRun`-before-`Shutdown` ordering.
  - Fixed `BlockRuntime` multi-run `run_ended` reset, forced-termination `EndRun` output discard,
    and downstream error attribution.
  - Hardened `Packet::make_mutable_buffer` / `make_mutable_builtin` with pre-validation and
    fallible CoW cloning, `KernelRunner::end_run_into` inactive termination handling,
    `MetadataPredicate::evaluate` unvalidated-predicate safety, and `GraphInner::send` /
    `dispatch` input type-id validation and single-recipient zero-copy ownership transfer.
  - Hardened C ABI contracts: `lmflow_ctx_emit` borrow release before rejected-packet drop,
    read-only `lmflow_contract_*` shared references, `tramp_end_run` null-context/error-kind
    handling, `lmflow_packet_metadata_key_at` embedded-NUL rejection, `lmflow_packet_new_buffer_uninit`
    null-descriptor rejection, `lmflow_kernel_runner_try_next` non-empty slot rejection, borrowed
    C packet transfer rules, observer callback lifetime across reset/free, custom type layout
    alignment validation, explicit output timestamp bound validation, and visible `\0` escaping in
    Rust-originated diagnostics.
  - Fixed feedback-register retirement and drop diagnostics, reentrant Rust `Graph` owner
    destruction, generation-scoped host-operation admission across `reset()`, backpressure wakeup
    races, deferred input close, and atomic plugin registration rollback.
- **C++ SDK headers, CLI, built-in kernels, and FFmpeg runtime loader.**
  - Hardened `mat.hpp` (`Mat::FromPacket` error snapshot before drop, `MatView::data()` constness,
    `IsContiguousBuffer` validation), `flow.hpp` (`Graph::error_message()`), `plugin.hpp` core
    ABI check, and CLI `finish_graph_run` shutdown/cleanup reporting and `__lmflow.route` /
    `__lmflow.block` labels.
  - Hardened the FFmpeg runtime loader (arch-independent allocator interposition detection, SysV
    `DT_HASH` chain validation, multilib `/etc/ld.so.cache` architecture filtering, cached pointer
    cleanup), FFmpeg media/capture kernels (CPU device verification, `OpenMemory` close order,
    capture handle release in `EndRun`/`Shutdown`), `image_io.cc` `noexcept` write callback,
    `SinkKernel` per-run reset, and `ZipKernel` partial-tag port resolution.
  - Hardened Windows plugin loading (plugin-directory-only private DLL search, markerless private
    dependency retention, duplicate-basename rejection) and numeric/Sum kernel edge cases.
- **Vulkan, OpenCL, and OpenCV adapters.**
  - Fixed Vulkan mapped-memory teardown (`Context::UnmapMemory` lifetime), descriptor-pool reuse at
    exact capacity, unsigned pixel-index math in `resize.comp`, and `UINT32_MAX` pixel-count bounds
    in `VkResize` / `VkAffine`.
  - Fixed OpenCL null-context image allocation rejection and zero-capacity external-image pool
    isolation.
  - Fixed OpenCV `PacketFromMat` empty-packet error propagation and documented the `CvView`
    read-only / `CvMutable` CoW contract.
- **Python bindings and async driver.**
  - Fixed `AsyncOutputEvents.__anext__` tail-packet and `DoneEvent` draining across termination,
    `Contract` and `Context` callback-lifetime guards, writable NumPy view revocation on packet
    transfer/`as_numpy()`, reentrant `Graph` last-reference destruction, `KernelRunner`
    serialization, `FfmpegKernelLoadError()` value return, `run_async` NaN/Inf validation,
    sequential interpreter reinitialization, and `.pyi` type-stub parity.
- **Configuration preflight, editor schema, and package metadata.**
  - Hardened duplicate effective node name checks, executor priority validation, `set_next_bound`
    index validation, include/subgraph depth limits, and JSON schema coverage.
  - Updated crates.io/PyPI package repository/homepage URLs to `laomou/lmflow` and refreshed
    yanked transitive lockfile entries (`serde`, `pin-project-lite`).

## [0.4.2] — 2026-12-17

### Changed

- **Centralized graph lifecycle, close admission, and output subscription contracts.** Rust now
  owns graph close/free admission, host callback quiescence, and output subscriptions
  (`OutputSubscription`), removing the duplicate C++ active-call barrier and centralizing the
  Python native callback execution boundary. Reentrant `Graph.close()` calls from any host
  callback (kernel, observer, wakeup, create, or contract) are rejected consistently instead of
  deadlocking.

- **Tightened Rust core module seams and unified N-D buffer internals.** Removed the internal
  `Graph::inner()` escape hatch and shallow `graph/api.rs` pass-through wrappers, promoted needed
  introspection queries onto `Graph`, and kept `GraphInner`/`NodeId`/`EdgeId`/`executor`
  crate-private. Unified N-D `BUFFER` descriptor validation, strided copy, and pooled allocation
  across `packet`, `ffi/packet`, and `mat`, and decoupled `executor` from `graph` behind a
  crate-private seam while keeping C ABI v4 and C++/Python/CLI interfaces unchanged.

### Fixed

- **Graph lifecycle, close, and cancellation hardening.** Fixed concurrent `Graph.close()`,
  free, wait, and cancel races, GIL/`state_mutex_` lock inversion, async driver and iterator
  teardown races, premature `KernelPhase::Close` on cancelled startup, and `wait_done` returning
  open-input errors after kernel aborts or completed cancellations. Opaque FFI graph handles now
  wait for admitted operations during free while preserving error string lifetimes, and
  `lmflow_graph_init_from_yaml[_file]` no longer holds graph slot locks across I/O or callbacks.

- **Output subscription and timestamp-bound delivery.** Dropping the last timestamp-bound poller
  clears the scheduler fast-path flag only when no other timestamp-bound poller or observer
  remains. `OutputSubscription` seals queues on close, unblocks producers, preserves terminal
  `Done` delivery under `PollerOverflow::Block` without duplicating explicit `Done` bounds, and
  invokes callbacks outside registry locks.

- **Executor startup, scheduling stats, and timeout arithmetic.** Executor startup is now
  transactional: worker creation failures return an error before entering `Running`, roll back
  partially started thread pools, and leave the graph retryable from `Initialized`. Executor
  queued statistics now include delayed tasks, and graph/poller waits avoid `Instant::now() +
  timeout` overflow panics on large timeouts.

- **Graph configuration, subgraph expansion, metadata comparison, and YAML parameters.** Rejected
  `source_rate` with parallel `max_in_flight`, duplicate subgraph boundary names, and duplicate
  graph outputs; resolved contradictory `sync_set` + `back_edges` validation; enforced
  `check_supported()` via the Rust API; prevented cross-boundary subgraph port collisions and
  ignored instance fields; compared mixed `i64`/`f64` metadata exactly without `f64` precision
  loss; avoided wrapping out-of-range unsigned YAML integers in Rust `i64` accessors; and ignored
  placeholder-like text inside YAML comments while preserving quoted, flow, and block scalar
  substitution.

- **DOT output escaping and summary formatting.** DOT output escapes control characters, route
  predicates, and runtime/queue labels without changing intentional literal backslash sequences,
  and fixes double-escaped newlines in `GraphPlan::to_dot` and `DotAnalysis::summary`.

- **Host callbacks, side packets, and tracing.** Core log callback replacement quiesces in-flight
  dispatches; wakeup callback panic logging releases the callback mutex before invoking the host
  log callback; replacing a graph side packet drops the previous packet outside graph locks; and
  trace thread metadata is bounded by ring capacity.

- **C ABI, plugin SDK, Mat, and concurrent packet safety.** `lmflow_packet_as_buffer`,
  `lmflow_packet_make_mutable_buffer`, poller, runner, and option FFI functions reject null
  output pointers before inspecting or mutating state; concurrent packet cloning is thread-safe;
  `RegisterKernelPlugin` bounds-checks `api->struct_size` before reading fields; `Mat::FromPacket`
  avoids leaking local packets on error; `make_mutable` avoids stale pointers on unwind; empty
  Mat ROIs keep the parent pointer instead of forming out-of-allocation pointers; and
  `lmflow_kernel_runner_set_side_packet` packet ownership is explicitly documented and tested.

- **Python bindings callback isolation, GIL, and argument validation.** Python C ABI callback
  trampolines catch Python, standard C++, and non-standard exceptions at every boundary; log
  callback replacement is GIL-safe and releases global references during `atexit`; `KernelRunner`
  releases the GIL across native C ABI calls; wakeup callback registration validates callables,
  guards against reentrant and finalizer deadlocks, and rolls back cleanly on error; timeout
  arguments (`Poller.next`, `Graph.wait_done`, `Graph.wait_until_idle`) and
  `Context.source_yield` reject NaN, infinities, negatives, and millisecond overflow; and
  Python 3.8 async driver and test compatibility is preserved.

- **FFmpeg audio/video codecs, media I/O, and runtime ABI manifests.** `VideoEncode` preserves
  input variable-frame-rate timestamps, rejects duplicate or decreasing timestamps, and attributes
  packet durations accurately under lookahead; `VideoDecode` supplies nominal fallback timestamps
  for PTS-less initial frames; audio resamplers drain on format, channel-layout, and timestamp
  transitions using a cumulative sample clock while propagating final AVIO flush failures;
  `AudioCapture` handles 0-sample priming frames, avoids `S64` conversion UB, propagates drain
  errors, and guards against 0-byte `memcpy`; audio decoder timestamps and AVIO seek/write extents
  guard against integer overflow; and native FFmpeg release archives now record exact runtime
  shared-library ABI requirements in `FFMPEG-ABI.txt`.

- **Image sequences, OpenCV, and C++ base kernels.** `ParseSequencePattern` accepts plain `%d`
  placeholders; `ImageSequenceRead` rejects index overflow instead of silently truncating;
  `ImageSequenceWrite` defers sequence index exhaustion until an additional frame exceeds the
  pattern range; OpenCV `CvWrap`, `CvView`, and `CvMutable` validate 2D dimensions and
  row/pixel/channel strides; and C++ base kernels and `flow.hpp` add CPU-device, null-data,
  overflow, and `Filter` timestamp checks.

- **Vulkan and OpenCL GPU adapters.** Vulkan validates dispatch dimensions and device limits,
  cleans up partial context construction and failed submits, makes pipeline/command/image/staging/
  mapped rollback and retirement non-throwing and transactional, and prevents fan-out
  `DownloadMapped`/`Download` single-map violations. OpenCL rejects invalid `DispatchSpec.work_dim`
  values and zero global work sizes before allocation and hardens context, kernel cache, image
  pool, and failed-unmap lifetimes. Both adapters validate CPU device, null data, and image
  validity in `Upload`/`Download`/`Enqueue`.

## [0.4.1] — 2026-12-11

### Changed

- **Bundled base/image kernels are now plugins for every enabled host.** The CLI and Python
extension always load all 26 bundled C++ kernels from `liblmflow_cpp_plugin`; the CLI keeps
Rust `FileSource`/`FileSink` built in, while Python fails import if its required base plugin
cannot load. Removed the redundant `LMFLOW_BUILD_KERNELS`, `LMFLOW_BUILD_KERNEL_PLUGINS`, and
`LMFLOW_BUILD_FFMPEG_KERNELS` switches. `lmflow::lmflow` is now core-only; native consumers
that want static bundled-kernel registration link `lmflow::kernels` explicitly.

### Added

- **Image sequences, generic frame ASCII, and media muxing.** `ImageSequenceRead` and
  `ImageSequenceWrite` read and write numbered PNG/JPEG files with printf-style patterns,
  optional start/step/count controls, and automatic output-directory creation. `ImageToAscii`
  converts any packed U8 grayscale or HWC frame—including decoded video frames—into one
  `STRING` packet per input. `MediaMux` stream-copies one encoded video input and one encoded
  audio input into an MP4 container without re-encoding. Examples live in
  `lmflow/examples/cv/` and `lmflow/examples/ffmpeg/media_mux.yaml`.

- **Python wheels now load FFmpeg audio/video kernels as optional plugins on Linux/macOS.**
  All eleven media operators live in separate plugins that resolve a compatible FFmpeg 7.x
  runtime from the host at import time. No FFmpeg binaries are redistributed, and missing
  or incompatible libraries leave the base extension usable. `lmflow.has_ffmpeg_kernels()`
  reports runtime availability; `lmflow.ffmpeg_kernel_load_error()` provides diagnostics.
  `LMFLOW_FFMPEG_LIBRARY_DIR` selects a nonstandard runtime directory and
  `LMFLOW_DISABLE_FFMPEG_KERNELS=1` skips loading. Windows wheels remain base/image-only.
  Wheel CI runs end-to-end MP3 and H.264/H.265 Python tests against FFmpeg 7.x.

- **Optional FFmpeg audio/video kernels.** Eleven C++ kernels cover capture, file input/output,
  MP3/WAV/H.264/H.265 encoding/decoding, and MP4 audio/video muxing. `AudioEncode`/`AudioDecode` select `mp3` or `wav`,
  and `VideoEncode`/`VideoDecode` select `h264` or `h265`, through the required `format` option.
  Enable `LMFLOW_BUILD_FFMPEG_PLUGINS=ON` and install the target-platform FFmpeg
development libraries; the native CMake build does not vendor or download FFmpeg. Examples
  live in `lmflow/examples/ffmpeg/`. CI builds and tests the FFmpeg configuration, and desktop
  releases add `linux-x86_64-ffmpeg` and `macos-arm64-ffmpeg` SDK variants. The new
  `LMFLOW_BUILD_FFMPEG_PLUGINS=ON` mode packages the 11 media operators under
  `bin/kernels/` and keeps the CLI FFmpeg-free; the release variants use this plugin layout.
  For these native SDK variants, FFmpeg remains an external runtime shared-library dependency.

- **Image kernel names aligned with audio/video naming.** `ImreadKernel`, `ImwriteKernel`,
  `ImencodeKernel`, and `ImdecodeKernel` are now `ImageRead`, `ImageWrite`, `ImageEncode`, and
  `ImageDecode`; update graph YAML and references accordingly.

### Fixed

- **FFmpeg 9 compatibility for audio encoding.** Query supported encoder sample formats
  through `avcodec_get_supported_config()` on FFmpeg 7.1+, avoiding the removed
  `AVCodec::sample_fmts` field while retaining compatibility with FFmpeg 5.1–7.0.

- **macOS Apple Silicon wheel dependency build.** Disable x265 assembly when building
  the FFmpeg test dependency because the pinned x265 archive references NEON primitives
  that are absent from its Apple Silicon static library.

## [0.4.0] — 2026-12-10

### Changed

- **PyPI distribution renamed from `lm-lmflow` to `pylmflow`.** The Python import name remains
  `lmflow`; update install commands to `pip install pylmflow`.

### Added

- **Usage-only LMFlow Agent Skill.** `.agents/skills/lmflow` documents direct CLI
  workflows, graph configuration, bundled kernels, and debugging for coding agents.

- **CLI task parameters.** `lmflow check-config` and `lmflow run` accept `-- key=value`
  arguments and substitute `${key}` in YAML scalar values before graph validation. Whole-value
  placeholders preserve scalar types, embedded placeholders insert text, and substitution covers
  included files and flow sequences.

- **Bundled image I/O, codec, and geometry kernels.** `ImreadKernel` and
  `ImwriteKernel` read/write PNG and JPEG through a portable, vendored stb backend;
  `ImencodeKernel`/`ImdecodeKernel` perform the same conversions in memory;
  and `ResizeKernel` (nearest), `CropKernel`, and `FlipKernel` operate on U8 grayscale
  or HWC images represented by Rust `Mat` buffers. `ImreadKernel` supports both a
  zero-input source mode with `options.path` and a one-input transform mode. All seven
  are ordinary registered kernels and can be composed inside native Blocks.

### Changed

- **Pruned the default bundled registry to 23 kernels.** Removed the no-op
  `NormalizeKernel` and the accidental `AbiProbeKernel` runtime registration;
  moved `FeedbackAddKernel`, `BatchSumKernel`, and `StringifyKernel` to test/example
  sources so they no longer appear as general-purpose built-ins.

### Fixed

- **macOS release runner.** Move wheel builds from the retired `macos-14` image to
  `macos-15` after GitHub retired macOS 14 hosted runners.

- **macOS CLI kernel registration.** Link the bundled C++ kernel archive with Cargo’s
  canonical `+whole-archive` modifier so `lmflow kernels --json` includes all built-in
  kernels in native SDK archives.

## [0.3.3] — 2026-08-28

### Changed

- **Minimum supported Python lowered from 3.9 to 3.8; the release now publishes `cp38` wheels.**
  `requires-python` becomes `>=3.8` and the cibuildwheel matrix gains `cp38-*`. The library source
  needed no changes to get there — it already carried `from __future__ import annotations`, so its
  PEP 585/604 annotations never evaluate at runtime, and its `asyncio` usage
  (`get_running_loop`/`create_task`/`wait_for`/`shield`) is all 3.7-era. Only the test suite had a
  hard 3.9 dependency: five cancellation tests called `asyncio.to_thread`, which arrived in 3.9, and
  now go through a module-local helper that falls back to `loop.run_in_executor` on 3.8.
  Consequences worth knowing:
  - **cibuildwheel is pinned back to 3.4.1 (from 4.2.0).** cibuildwheel 4.0 removed `cp38` from the
    set of targets it can build at all — with 4.x, a `cp38-*` entry matches nothing rather than
    failing loudly. 3.4.1 is the last release that builds `cp38`, and it still covers `cp38`–`cp314`,
    comfortably wider than the `cp38`–`cp312` this project pins explicitly. The only thing given up
    is `cp315`, which is unreleased and outside the pinned matrix regardless.
  - **`cp38` ships for Linux only** (`manylinux_2_28` x86_64). Python 3.8 predates Apple Silicon and
    has no macOS arm64 build, while the release workflow's Mac runner is `macos-14` (arm64), so
    `cp38-macosx_*` is skipped. This follows the existing decision not to ship Intel-Mac wheels.
  - **CI's `python` job now runs on a `['3.8', '3.11']` matrix.** A declared floor that nothing
    exercises is not a floor: the `asyncio.to_thread` calls above were valid 3.8 *syntax*, so
    `compileall` accepted them and the `cp38` wheel's `test-command` (import plus a smoke graph)
    would have passed too — the break only appears when the suite actually runs on 3.8.

## [0.3.2] — 2026-08-25

### Added

- **Vulkan adapter: GPU→CPU staging read-back (`lmflow::vk::Download`).** Device-only memory — a
  device with no `DEVICE_LOCAL|HOST_VISIBLE` type, i.e. the classic discrete-GPU case — now reads
  back by copying the device buffer through a host-visible staging buffer, mirroring the existing
  upload staging path in reverse (device → staging → host). The full GPU→CPU round trip therefore
  works on such devices. `Context::SubmitLocked` gained an optional wait-stage argument so the
  read-back copy waits on the producer at the `TRANSFER` stage; existing compute submits are
  unchanged. The staging upload/read-back code paths are now exercised on unified-memory devices
  (including CI's lavapipe) via `LMFLOW_VK_FORCE_STAGING=1`, where a second ctest
  (`lmflow_vulkan_resize_test_staging`) re-runs the same resize cases with staging forced and
  checks them against the same CPU reference as the direct-map run, so both paths are validated
  against one oracle.
  The hardware precondition — a device that truly lacks a host-visible memory type — remains
  unverified and still requires real discrete-GPU hardware.
- **Vulkan and OpenCL adapters: an element-wise affine kernel (`VkAffine` / `OclAffine`).**
  `out = in * scale + shift` over F32, the same semantics as the CPU `AffineKernel`, mirrored across
  both backends (a 25-line SPIR-V shader on Vulkan, a runtime CL source string on OpenCL). Until now
  each GPU adapter shipped exactly one compute kernel (`resize`), so the break-even the adapters are
  built for — "chain two or three GPU ops and keep the intermediate off the host" — could not be
  formed at all: there was no second op to chain. `resize → affine` (resize then normalize) is the
  canonical image-preprocessing pair, and it is the first workload that actually exercises the
  device-buffer pool across dispatches. A new `lmflow_{vulkan,opencl}_chain_test` runs
  `Upload → Resize → Affine → Download` — the whole graph has a single `Download`, so the
  `Resize → Affine` intermediate stays a device-resident `Image` — and checks the result against a
  CPU reference (`affine(resize(in))`); it also covers `affine` on its own. The Vulkan case is
  validated on lavapipe, including under `LMFLOW_VK_FORCE_STAGING=1`.
- **Vulkan and OpenCL adapters: the CPU↔GPU bridge kernels now ship registered in the kernels
  archive.** `VkUpload` / `VkDownload` / `OclUpload` / `OclDownload` were provided only as classes in
  the adapter headers (which deliberately do not self-register — a header included by many TUs would
  register in each), so every host wanting a `CPU → GPU → CPU` graph had to write the two-line
  registration itself, and only the tests did. They are now registered once from a `kernels/bridge.cc`
  in each adapter's whole-archive-linked kernels library, alongside `resize` and `affine`. Linking
  `lmflow::vulkan_kernels` / `lmflow::opencl_kernels` now yields a graph-ready
  `Upload → … → Download` pipeline out of the box; the duplicate registrations were removed from the
  tests that link the archive.

  Compatibility: the archive now claims those four names, so a host that links it **and** registers
  one of them itself should drop its own registration. Registering a name twice is an error, but
  `LMFLOW_REGISTER_KERNEL_AS` does not check the return value — the second registration is silently
  dropped and which one wins depends on static-initialisation order. Registering the same class twice
  is therefore harmless, but a host that wants its *own* bridge kernel under one of these names must
  pick a different name instead. Hosts that link only `lmflow::vulkan` / `lmflow::opencl` (the plumbing
  headers, without the kernels archive) are unaffected and still register whatever they like.
- **Per-invocation execution trace with Chrome Trace export (`trace_capacity` + `to_chrome_trace`).**
  The engine already exposed rich *aggregate* per-node stats (total/max process time, throughput, queue
  high-water marks, e2e latency percentiles) and a diagnostic DOT view, but nothing answered "which node
  ran *when*, on which worker thread, and for how long" — the question aggregates cannot. Setting
  `trace_capacity: N` (a bounded event-ring size, `0` = off, the default) at the YAML top level now makes
  every Open/Process/Close callback record one span into a fixed-size ring (oldest dropped when full, so
  memory stays bounded), tagged with node, kernel, worker-thread lane, start/duration, and the aligned
  input timestamp. `graph.to_chrome_trace()` (Rust `Graph`, C `lmflow_graph_to_chrome_trace`, and Python)
  exports the ring as Chrome Trace Event Format JSON, loadable directly in `chrome://tracing` or perfetto.
  Enabling it forces `stats: full` (per-call timing is required), exactly as `watchdog_ms > 0` already
  does, so it is a profiling aid rather than a steady-state production setting; with tracing off the
  hot path is unchanged (the scheduler never reads the clock) and the exporter returns an empty trace.

### Fixed

- **Vulkan buffer pool: reuse was gated on the memory allocation size, not the buffer size.**
  `Image::Allocate` recorded `capacity = requirements.size` while creating the `VkBuffer` with
  `size = bytes`. The Vulkan spec permits `requirements.size > info.size`, so on a driver that pads,
  a request could match — and reuse — a `VkBuffer` genuinely too small for it: `vkCmdCopyBuffer`
  would copy out of bounds and the `VK_WHOLE_SIZE` descriptor would resolve to a shorter range than
  the host assumed. `capacity` is now the buffer's creation size. Note CI cannot catch this class of
  bug: lavapipe reports zero padding for every size measured, so the reuse mismatch never occurs
  there. The staging pool was already correct; the two now agree.
- **OpenCL buffer pool: reuse ignored every `cl_mem_flags` bit except `CL_MEM_ALLOC_HOST_PTR`.**
  `Image::Allocate` takes caller-supplied flags (defaulting to `CL_MEM_READ_WRITE`), so a host that
  allocated with `CL_MEM_READ_ONLY` — or any `CL_MEM_HOST_*` restriction — could have that buffer
  recycled and handed to a default read-write request as a kernel *output*, which is undefined
  behaviour per the OpenCL spec and entirely silent. Slots now record the effective flags and reuse
  requires them to be equal.
- **OpenCL buffer pool: recorded capacity ratcheted downwards.** `Image::Reset` recorded
  `capacity = byte_size()` (the logical size) rather than the size the buffer was created with, so
  a large buffer that had been reused by a smaller request came back to the pool understating its
  capacity. Large requests then stopped matching it while it kept occupying a slot and its real
  device memory. `Image` now carries the creation size through to the pool.
- **Both adapters: a full pool discarded the buffer that had just been returned.** All three pools
  destroyed the incoming buffer once full, keeping the eight older ones. Under a workload whose
  sizes grow, the pool filled with buffers too small to ever match again while every new larger
  buffer was destroyed on return — the pool never hit and still held the memory. A full pool now
  evicts its *smallest* slot instead (which may be the incoming one, when that is the smallest).
- **Both adapters: pools were bounded by slot count only.** Eight 24 MB frames is 192 MB retained
  for the process lifetime — staging is host-visible memory, the `Image` pool is device memory, and
  neither is trimmed before `Context` teardown. Both pools now also carry a byte ceiling.

### Changed

- **Vulkan adapter: the staging and `Image` pools share one implementation.** They were near-identical
  copies, which is how the eviction bug above came to exist in both; `Retired` likewise carried two
  parallel `recycle_*` booleans. There is now a single `BufferSlot`/`BufferPool` with one
  `TryAcquireLocked`/`RecycleLocked` pair, and `Retired` carries one `Reclaim` tag.
- **Both adapters: pool hit/miss counters, and tests that assert on them.** The only benefit pooling
  offers is "steady-state sizes stop asking the driver for memory", and nothing covered it — the
  numeric tests do not care how many allocations happened, so making the pool never hit would have
  left every test green. New `lmflow_vulkan_pool_test` / `lmflow_opencl_pool_test` assert zero new
  allocations across 20 same-size rounds, that a full pool still serves the largest size (this fails
  against the old eviction policy), that OpenCL never crosses flag boundaries (this fails against the
  old flag matching), and that neither ceiling is exceeded.


- **Vulkan adapter: staging buffers are pooled and reused instead of allocated per transfer.**
  On the staging upload/read-back paths (the discrete-GPU case, and any run with
  `LMFLOW_VK_FORCE_STAGING=1`), each `Upload`/`Download` previously created a host-visible buffer
  with its own `vkAllocateMemory` and destroyed it after the copy. Staging buffers are now drawn
  from a best-fit pool on the `Context` (usage `TRANSFER_SRC|TRANSFER_DST`, so one pool serves both
  directions) and returned to it once the transfer's timeline value completes — the *same* deferred
  reclamation that already made destruction safe now makes recycling safe, so there is no host wait
  and no new use-after-free surface. A steady-state fixed-size resize allocates staging once and
  then reuses it every frame (measured on lavapipe: 10 staging transfers → 2 allocations + 8
  reuses), keeping `vkAllocateMemory` clear of `maxMemoryAllocationCount`. Output is unchanged —
  `lmflow_vulkan_resize_test_staging` re-runs the same cases with staging forced and checks them
  against the same in-test CPU reference (1e-3 tolerance) as the direct-map run.
- **Vulkan & OpenCL adapters: device buffers (`Image`) are pooled and reused instead of allocated
  per upload/dispatch.** Every `Upload` and every dispatch output previously created a device
  buffer with its own allocation (`vkCreateBuffer` + `vkAllocateMemory` on Vulkan;
  `clCreateBuffer` on OpenCL) and destroyed it when the last reference dropped. Compute buffers
  are now drawn from a best-fit pool on the `Context` and returned to it once the GPU is done with
  them, so a steady-state pipeline allocates once and then reuses every frame (measured on
  lavapipe: the 5-case resize test does 5 allocations + 5 reuses; the bench's tight loop runs
  clean). Pooling changes nothing semantically — memory type / host-mapped flags are matched or
  re-derived, so zero-copy download and forced-staging paths behave identically.
  - **Vulkan** recycles through the *same* timeline-based deferred reclamation that already made
    destruction safe: a buffer goes back to the pool only when `ReclaimUpTo` sees its timeline
    value completed, so there is no host wait and no new use-after-free surface. The pool splits
    device-local vs host-visible buffers so unified and discrete paths never mix.
  - **OpenCL** relies on the single in-order queue: a recycled `cl_mem` is reused by a new
    `Image`, and the new producer's enqueue is sequenced after every old consumer command, so the
    "return must follow the sync point" requirement holds by queue ordering — no host wait. (This
    was noted as deferred in earlier code; the in-order queue makes it free.) Pooled buffers are
    split by the `CL_MEM_ALLOC_HOST_PTR` flag so zero-copy download buffers never mix with plain
    ones.
  - Both pools are bounded (8 slots) so size-growing workloads can't accumulate stale buffers;
    each adapter's `Context` destructor destroys whatever remains.
- **Vulkan adapter: `VkDownload` no longer fails at `Open` on device-only memory.** With staging
  read-back implemented — and guaranteed feasible, since the Vulkan spec requires at least one
  `HOST_VISIBLE|HOST_COHERENT` memory type — the previous "staging read-back path is not
  implemented" rejection is removed.

### Fixed

- **Output poller could silently drop tail packets at end-of-stream under load.** `Poller::next`
  (and `try_next_result`) treated an edge's `closed` flag as "the queue is empty" and returned `None`
  without a final drain. But `closed` only latches "no more packets will be *enqueued*": a producer
  can enqueue the last packet(s) and close the edge in the window between the poller's empty `pop`
  and its `closed` check, so a consumer preempted in that window (common on a busy/few-core machine)
  abandoned packets that were already queued. The closed branch now does a final `pop`, mirroring
  the existing idle branch. This is the root cause of the rare
  `peak_queue_depth_is_a_high_water_mark` flake observed on the macOS CI runner; a contended
  regression test (`blocking_next_drains_tail_when_edge_closes_mid_drain`) drops packets without
  the fix and passes with it.
- **`lmflow_poller_try_next_status` could report `CLOSED` with packets still queued.** The same race
  one level up, at the C ABI: on `Ok(None)` the entrypoint decided `CLOSED` vs `WOULD_BLOCK` from a
  *second, later* `is_closed()` load, so a producer that enqueued and closed in between made it
  report end-of-stream over a non-empty queue — and a C consumer treating `CLOSED` as "stop draining"
  lost those packets. It now requires `is_closed() && is_empty()`, returning `WOULD_BLOCK` while the
  queue still holds packets. `lmflow_poller_next_status` / `next_timeout` were never affected (their
  `Ok(None)` already includes the final drain), nor was
  `lmflow_kernel_runner_try_output` (it maps `Ok(None)` to `WOULD_BLOCK` unconditionally).

## [0.3.1] — 2026-08-18

### Changed

- Bump the crate, Python package, native SDK, and bundled examples to `0.3.1`.

## [0.3.0] — 2026-08-07

### Added

- Output Pollers and observers can now opt into timestamp-bound events through the existing
  `lmflow_graph_add_poller_ex` / `lmflow_graph_observe_ex` APIs. Bounds arrive as monotonic empty
  packets and terminate with `LMFLOW_TS_DONE`; Rust and Python expose matching opt-in helpers.

- Optional OpenCV interop now provides `lmflow::AdoptMat` for zero-copy ownership of normal
  `cv::Mat` allocations and non-contiguous ROIs, while preserving copy-on-write isolation.

- Python `Packet.from_numpy()` and `send(ndarray)` now adopt NumPy storage without copying. The
  array remains alive and read-only while retained by the graph; final release safely reacquires
  the GIL, restores its original writeability, and copy-on-write protects Python-owned input.

- `lmflow_packet_adopt_buffer` and `lmflow::Packet::AdoptBuffer` provide zero-copy ownership
  transfer for validated external CPU buffers. The last packet reference invokes a caller-provided
  release callback exactly once; read-only or shared adopted buffers copy only when made mutable.

### Fixed

- **External buffer descriptors are validated before memory access.**
  `lmflow_packet_from_buffer` now rejects non-CPU devices, unknown flags, non-zero reserved or
  unused fields, invalid dimensions/dtypes/strides, null data for non-empty views, and overflowing
  allocation sizes or pointer offsets before dereferencing the caller's data. Valid
  negative-stride, broadcast, and non-contiguous CPU views remain supported.
- **Thread-pool CoW no longer retains producer references across dispatch.**
  Invocation inputs are released as soon as the kernel returns, and downstream workers are
  woken only after producer staging references are cleared. Linear pipelines therefore keep
  zero-copy mutation on thread pools, while fan-out still copies to preserve branch isolation.

### Changed

- **BREAKING — custom types now require one canonical descriptor.** The name-only
  `lmflow_register_type_name` C API is removed. Custom `type_id` values must equal
  `lmflow_type_id(stable_name)`, and registration always supplies the stable name, size, and
  alignment through `lmflow_register_type_descriptor`. C++, Rust, C, and Python now use the same
  stable-name hash entry point. Removing the old C ABI symbol bumps `LMFLOW_ABI_VERSION` from 3 to
  4.
- **BREAKING — kernel registration is now link-driven.** Bundled C++ kernels self-register when
  `lmflow::lmflow` / `lmflow::kernels` is linked. The manual
  `lmflow_register_builtin_kernels` entry point and the name-only
  `lmflow_registered_kernel_count` / `lmflow_registered_kernel_name` enumeration APIs are removed;
  Python likewise no longer exposes `register_builtin_kernels()` or `registered_kernels()`. The
  pure Rust engine also no longer installs `PassThrough` / `Sink` while building a graph; Rust
  hosts register every kernel explicitly. These removed C ABI symbols bump
  `LMFLOW_ABI_VERSION` from 2 to 3.
- **Graph runtime module layout.** The former monolithic graph implementation is split into
  dedicated Poller, node/readiness, backpressure, runtime scheduling, and lifecycle files without
  changing the public API or execution behavior.
- **BREAKING — nodes without an `executor` now run on a real default thread pool, not the host
  thread.** The engine creates a default executor named `default`, sized to
  `available_parallelism()`, and every node that names no executor is bound to it. Previously such
  nodes ran on the host thread and only advanced while the host sat inside `wait_done` /
  `wait_until_idle` / `poller.next` / a blocking `send` — a graph that only ever called `send` never
  progressed at all. That surprise is gone; the cost is that **default execution is now concurrent
  and its order is no longer deterministic**, and Python kernels now contend for the GIL by default.
- **BREAKING — `Graph::executor_names()` now includes the default executor as its first entry.**
  A graph declaring one pool `cpu` reports `["default", "cpu"]` rather than `["cpu"]`.
- **BREAKING — the DOT string `@main` no longer exists.** Node placement is always rendered as
  `@<executor name>`, so host-thread nodes now show `@default` (or whatever the delegating executor
  is called). Delegating executors keep the white fill and are listed in the executor legend as
  `host thread (delegating)`; the standalone `legend_main` box is gone.
- **`max_in_flight > 1` is now validated against the resolved executor's thread count** rather than
  against "did you write an `executor` field". Since the default pool is multi-threaded, a node on
  the default executor may now set `max_in_flight > 1` (ADR #29). Single-threaded pools and
  delegating executors still reject it.
- **Source nodes are rejected only on delegating executors**, not on "no executor" — the default
  pool is a valid home for a source. Multiple cooperative sources may share even a single-thread
  pool; a source that blocks inside its own `process` still occupies that worker.

### Added

- **`DelegatingExecutor` — host-thread execution is now an executor type**, selected with
  `type: "DelegatingExecutor"`. It owns no threads and hands ready nodes back to the host thread,
  restoring the old default's guarantees: zero concurrency, deterministic order, straightforward
  debugging, and Python kernels free of GIL contention. Declare one and point nodes at it:

  ```yaml
  executors:
    - { name: "host", type: "DelegatingExecutor" }
  nodes:
    - { name: draw, kernel: Overlay, executor: "host" }
  ```

  `num_threads` / `affinity` / `priority` on a delegating executor are rejected rather than silently
  ignored.
- **`default` is now a reserved executor name.** Everything in `executors` is the host's own
  executor and must be named; the default executor is engine-owned and not configurable. Declaring
  `name: "default"`, or an entry with an empty name, is an error. To control threads / affinity /
  priority, declare your own pool and point the nodes at it.
- **`Graph::pump_step()`** is documented as the way for a host that owns its own event loop to
  advance delegating-executor nodes without blocking, and is now exposed consistently through the
  Rust API, C ABI (`lmflow_graph_pump_step`) and Python binding.
- **Event-loop wakeups for delegated execution.** Rust `Graph::set_wakeup_callback` and C
  `lmflow_graph_set_wakeup_callback` provide a coalesced edge-triggered notification when the host
  should drain `pump_step()`. Qt/libuv hosts can post it into their own loop; Python offers
  `await graph.run_async()` backed by `asyncio.call_soon_threadsafe`, without polling.
- **Delegated execution is serialized and fair per graph.** Concurrent host callers cannot execute
  delegated kernels simultaneously, and multiple `DelegatingExecutor` queues are pumped
  round-robin instead of giving permanent priority to the first one.
- **Cooperative source scheduling.** Source kernels can call Rust `source_yield(Duration)`, C/C++
  `lmflow_ctx_source_yield` / `Context::SourceYield(delay_ms)`, or Python
  `cc.source_yield(delay_seconds)` to release their worker and request a later invocation. YAML
  `rate: N` now uses the same delayed executor queue instead of sleeping on a worker thread.
- **Executor runtime state in DOT diagnostics.** Executor legend boxes now show current queued and
  running tasks, thread capacity, peak queued tasks, and completed tasks. These counters are
  embedded in compact/diagnostics visualization rather than exposed as another public stats API.
- **Python `lmflow.KernelError`.** An execution failure now raises a dedicated exception instead of
  a bare `RuntimeError`, so hosts can tell "a kernel failed" apart from a cancellation or a
  bad-state error. It derives from `RuntimeError`, so existing `except RuntimeError` code keeps
  working. Note the engine reports graph stalls with the same status code, so an unsatisfiable
  graph surfaces here too — the message distinguishes them (`kernel failed: ...` vs `wait_done: ...`).

### Fixed

- **A graph whose every node named an executor no longer logs a bogus
  ``executor `` is defined but not used`` warning.** The implicitly created default executor is
  exempt from the unused-pool check.

### Added

- **Layered Graphviz views and live node states.** Rust, C, and Python hosts can select topology,
  compact, or full diagnostics output. Compact mode keeps node state and core throughput/latency
  statistics while hiding per-port and Poller detail. Statistics-enabled views show
  `CREATED`/`IDLE`/`RUNNING`/`CLOSED`/`ERROR` with border colors, leaving node fill available for
  the latency heat map.
- **Native Windows/MSVC CI coverage.** Windows now builds and runs the Rust engine with the
  bundled C++ kernels, compiles the public C/C++ headers and header-only tests with MSVC, validates
  Debug and Release Visual Studio CMake builds, installs and consumes the native SDK through
  a minimal `find_package` ABI smoke, and builds/runs the Python extension. CMake now selects
  `lmflow.lib`, propagates
  Rust's required Windows system libraries, and keeps the MSVC runtime consistent with rustc.
- **Backpressure-aware graph visualization.** Statistics-enabled Graphviz output now shows the
  global packet watermark, per-input queue capacity/occupancy/reservations, and Poller
  capacity/occupancy/drop state. Multi-port nodes include a compact port table; active stalls are
  red, likely missing aligned inputs are yellow, and historical stalls or drops are amber. Healthy
  edges stay compact. Durations use adaptive units, a diagnostics legend explains the styling,
  SVG tooltips retain detailed snapshots, and the title includes the current run's elapsed time.
- **Ranked hotspot and pressure-path visualization.** Diagnostics ranks the five most actionable
  nodes and input ports, then traces active queue/alignment stalls backward through their producer
  chain. Direct causes retain red/yellow styling while upstream propagation is purple. A new Python
  example periodically exports DOT and optionally renders live SVG snapshots with Graphviz.
- **Global-watermark and Poller backpressure diagnostics.** Rust input and Poller handles expose
  active waiters, event counts, and blocked durations. Exponentially rate-limited WARN/INFO logs
  and graph dumps include port, policy, capacity, occupancy, timeout, and drop context; reset clears
  the new runtime statistics.
- **Actionable internal backpressure diagnostics.** Exponentially rate-limited WARN messages now
  identify the producer, consumer port, effective capacity, queue occupancy, reservations, and
  incoming batch. Matching INFO messages report recovery duration, while terminal stall errors
  list the exact blocked queue relationships instead of producer names alone.
- **Per-input queue backpressure observability.** Rust and C hosts can inspect current and peak
  packet/byte occupancy, pending reservations, active producer blocking, block event counts, and
  cumulative blocked time. DOT and graph dumps include aggregate backpressure diagnostics, with
  reset, cancellation, `max_in_flight`, and long-running diamond coverage.
- **Per-port packet capacities for internal inputs.** The unified `input_queues` object provides
  node defaults plus per-port packet overrides. Queue byte occupancy remains observable for
  diagnostics, but capacity enforcement is intentionally packet-only.
- **Cooperative lossless backpressure for internal edges.** A node can set `input_queues.packets`
  to bound each forward input queue without blocking executor threads.
  Producers retain completed staging and yield; dequeue resumes the pending flush. Source nodes,
  diamond fanout/join graphs, close output, cancellation, and impossible alignment stalls are
  covered by dedicated tests. The option is mutually exclusive with lossy `fixed_size`.
- **Bounded Poller queues and complete output accounting.** Poller-retained packets now count
  toward the global packet watermark and packet/byte diagnostic counters. New bounded Pollers support `block`, `drop_oldest`,
  `drop_newest`, and capacity-1 `latest`; lossy policies expose drop counts and warnings.
  Releasing a Poller unregisters it, clears its accounted queue, and wakes blocked producers.

- **Two-level port type checking.** When a producer output and consumer input both declare
  concrete, different types, graph construction now fails immediately with the edge, nodes,
  ports and type names in the diagnostic. An `any` endpoint remains dynamic and is checked
  packet-by-packet at runtime. Kernel emissions are also validated against the kernel's own
  output contract before dispatch, including packets emitted from `Close` or directly to a
  graph output.
- **`InteropType` for Rust-defined cross-language payloads.** An unsafe implementation
  centralizes the ABI-layout and stable-type-name promise; `Packet::from_interop` derives and
  registers the type id from that name.

### Changed

- **GitHub Actions Node 24 migration.** Official checkout, Python setup, artifact, and Pages actions
  now use their Node 24-based major versions. Rust toolchain component lists are quoted so YAML does
  not reinterpret `clippy` or `miri` as unexpected action inputs.
- **Large-graph Graphviz readability.** Statistics-enabled titles summarize running, error,
  blocked, waiting, and dropped hotspots. Compact view omits zero-valued throughput and queue
  details from inactive nodes. Long node, kernel, cluster, executor, and port labels are truncated
  while SVG tooltips retain full names. Stable executor/state ordering, executor groups, and tuned
  rank spacing reduce crossings without merging distinct multi-port edges.
- **Interval Graphviz diagnostics and bottleneck reasons.** Statistics views retain cumulative
  totals while showing deltas and throughput since the previous export of the same view (or since
  `start` for the first export). Edges and Pollers include interval backpressure/drop changes and
  identify likely causes such as a full consumer queue, missing aligned input, slow downstream
  drain, global packet watermark, or slow/dropping subscriber. Reset clears the private baselines.
- **Portable Python binding type identities.** Binding-only wrapper classes now live outside the
  public C++ `lmflow` namespace, eliminating LTO ODR conflicts with `flow.hpp`. MSVC registration
  bindings use unambiguous lambdas, and the Windows wheel step stops immediately if installation
  fails instead of running tests against a missing package. The thin binding module also disables
  pybind11's automatic full LTO, avoiding serialized GCC LTRANS jobs while leaving the Rust engine
  optimized by its release profile.

### Fixed

- **Internal backpressure false-stall detection.** An idle snapshot with retained producer staging
  now triggers a full readiness rescan and flush retry before reporting a deadlock. This prevents
  bounded diamond pipelines from being rejected during a transient scheduling window while
  preserving errors for genuinely impossible input alignment.
- **C ABI version 2.** The boolean `lmflow_graph_to_dot` entry point is removed; callers must use
  `lmflow_graph_to_dot_view` with an explicit topology, compact, or diagnostics view.
- **Consistent and render-tested Graphviz snapshots.** One statistics-enabled DOT export now uses
  a single timestamp for the title, nodes, input queues, graph inputs, and Pollers. CI also renders
  representative plain and diagnostic DOT through Graphviz to catch invalid SVG output.
- **Rust API breaking change:** `Packet::new_interop` is now `unsafe`, because an arbitrary
  `T` plus arbitrary id cannot prove that foreign readers use the same ABI layout. It also
  rejects ids `0..=15`, which are reserved for engine-owned built-in layouts. Use
  `Packet::from_i64` / other built-in constructors, or implement `InteropType` and call
  `Packet::from_interop`.
- **Strict custom type descriptors.** Custom identities can now register the stable name,
  `size`, and `align` behind a `type_id`. Exact repeats are idempotent, while id/name/layout
  conflicts fail instead of silently passing a numeric hash comparison. C++ typed packets and
  contracts register automatically; Rust `InteropType` does the same. Registered fixed-size
  foreign payloads now contribute their shallow object size to byte-watermark accounting.

## [0.2.0] — 2026-08-04

### Added

- **Node-level error policy `on_error: abort | skip`.** `abort` (the default) keeps the
  historical behaviour of failing the whole graph on the first kernel error. `skip`
  discards only the offending packet, **advances the downstream timestamp bound**, counts
  it and logs a warning, then carries on — a long-running realtime pipeline should not die
  because one frame was bad. Advancing the bound is the essential part: without it, one bad
  frame escalates into a stalled graph. There are deliberately only two values; `skip`
  always counts and logs, so a separate `log` mode would add nothing. Applies to
  per-packet failures only — an `Open`/`Close` failure still fails `start()`.
- **Declarative source pacing `rate: N` (Hz).** The engine guarantees at least `1/rate`
  seconds between `process` calls on a source node, so the kernel needs no timing code of
  its own. Throttling happens before entering the kernel while holding no engine lock, and
  is measured from the actual release time to avoid drift. Source nodes only.
- **`Graph::reset()` — re-run while keeping opened kernel instances.** After termination, a
  graph can be reset and started again without re-running `Open`, so an expensive one-off
  such as loading a model is not repeated per session. Requires the graph to be terminated
  and idle. Exposed on all three surfaces: `Graph::reset()` (Rust), `lmflow_graph_reset()`
  (C ABI — the one added symbol this release), `Graph.reset()` (Python).
- **`LMFLOW_RET_CHECK(cc, cond)` / `LMFLOW_RET_CHECK_MSG(cc, cond, msg)`** in `flow.hpp`.
  Only an `int32_t` crosses the ABI, so the failure *text* travels a separate channel —
  meaning `return Status::Error()` hands the host a code with no reason. These macros bind
  "fail" and "say why" into one action, stamping in the stringified condition plus
  `__FILE__:__LINE__`. All 18 bundled kernels now use them. `KernelAdapter` also routes
  `std::exception::what()` into the context, so thrown exceptions no longer lose their text.
- **F16 (`binary16`) support in the tensor preprocessing kernels** — `Cast`, `Affine`,
  `Clamp`, `Reduce` now accept and produce `dtype: f16`. Conversion is a self-contained
  software implementation, deliberately not `_Float16` or F16C/NEON intrinsics: MSVC has no
  portable half type, intrinsics need per-architecture dispatch, and preprocessing is not
  the innermost inference loop. Because it depends on no compiler, the rounding behaviour is
  pinned by tests. Round-to-nearest, ties-to-even; `double → half` converts straight from
  the double bit pattern rather than via `float`, avoiding double rounding.
- **`batch` input policy now supports multiple input ports.** A batch is `capacity`
  *aligned tuples* — the `sync` alignment run `capacity` times — so per-port counts may
  differ when a port has no packet at a given aligned timestamp. It is deliberately *not*
  "each port counts to `capacity` independently", which would pair port 0's k-th packet with
  port 1's k-th packet even when they are different frames, silently. No API or ABI change
  was needed: `input_count(i)` / `input_at(i, k)` were already per-port.
- **Documentation site** at <https://laomou.github.io/lm-flow/> covering all three
  surfaces: Rust (rustdoc), C/C++ (hand-written guide), Python (pdoc), plus the design
  document. The Rust crate front page and the main public types are now documented in
  English, and `cargo test --doc` runs real examples for the first time.
- **Long-run memory soak test** for the global watermarks (`tests/soak.rs`, `#[ignore]` by
  default). Asserts that RSS growth is bounded by the *watermark* rather than by total
  throughput, so the bound is independent of run length.

### Fixed

- **Rare pool-drain false stall.** A claimed `max_in_flight` invocation is now counted before it
  leaves the node scheduler lock, closing a tiny window where `wait_done` could observe the pool as
  idle and incorrectly report unclosed nodes.
- **`cmake/engine.cmake` picked the wrong cargo profile under multi-config generators.**
  `CMAKE_BUILD_TYPE` is only meaningful for single-config generators; with Ninja
  Multi-Config or Visual Studio the configuration is chosen at build time via `--config`.
  The old configure-time check therefore fell back to `debug`, so
  `cmake --build --config Release` compiled the C++ side as Release while linking an
  **unoptimized debug engine**, with no warning. Single-config generators were unaffected.
- Several documentation defects that would actively mislead: `flow.h` listed the 18 bundled
  kernels **without** their `Kernel` name suffix (copying those names produces "kernel not
  registered"), claimed the `builtin-kernels` feature was on by default when it is off, and
  listed only three of the five input policies. `config.rs` claimed `max_in_flight > 1` was
  unimplemented. The Python `__all__` omitted four public symbols including
  `register_builtin_kernels()`, which is the first line of the README's Python quick start —
  so it was missing from the generated API docs.

### Changed

- `NormalizeTypeId` in `flow.hpp` is now `constexpr` (was `inline`), so the C++ side can
  assert the `type_id` hash at compile time. Source-compatible.
- The crate now declares `homepage` and `documentation` metadata.

### Notes

- `LMFLOW_ABI_VERSION` stays at **1**. This release only adds functions
  (`lmflow_graph_reset` and the type-descriptor queries/registration); no cross-boundary struct
  layout changed, which is the documented trigger for bumping it.
- Both F16 and multi-port `batch` *widen* what is accepted — configurations that previously
  failed at graph-build time now work. Nothing that used to work behaves differently.

## [0.1.1] — 2026-08-03

Release plumbing only, no engine changes: README install instructions, a CI guard that
keeps the crate publishable (`cargo publish --dry-run` — `cpp/` and `include/` live outside
the crate directory, so a path change could silently break publishing), and idempotent
re-runs of the release workflow.

## [0.1.0] — 2026-08-02

First public release. Rust engine (scheduler, executors, edge queues, topology, YAML)
behind a stable C ABI, with kernels written in Rust, C++ or Python through one
language-agnostic registry. Timestamp alignment and bound propagation, five input policies,
feedback edges, subgraphs, side packets, copy-on-write packets, per-node statistics with a
watchdog, DOT export, thread pools with CPU affinity and realtime priority, and
cross-compilation to Android / iOS / HarmonyOS.

Note: the `v0.1.0` git tag and its GitHub Release were removed after publication; the
crates.io and PyPI artifacts remain available.

[Unreleased]: https://github.com/lmflow-ai/lmflow/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/lmflow-ai/lmflow/releases/tag/v0.10.0
[0.9.0]: https://github.com/lmflow-ai/lmflow/releases/tag/v0.9.0
[0.8.0]: https://github.com/lmflow-ai/lmflow/releases/tag/v0.8.0
[0.7.0]: https://github.com/lmflow-ai/lmflow/releases/tag/v0.7.0
[0.5.1]: https://github.com/laomou/lmflow/releases/tag/v0.5.1
[0.5.0]: https://github.com/laomou/lmflow/releases/tag/v0.5.0
[0.4.2]: https://github.com/laomou/lmflow/releases/tag/v0.4.2
[0.4.1]: https://github.com/laomou/lm-flow/releases/tag/v0.4.1
[0.4.0]: https://github.com/laomou/lm-flow/releases/tag/v0.4.0
[0.3.3]: https://github.com/laomou/lm-flow/releases/tag/v0.3.3
[0.3.2]: https://github.com/laomou/lm-flow/releases/tag/v0.3.2
[0.3.1]: https://github.com/laomou/lm-flow/releases/tag/v0.3.1
[0.3.0]: https://github.com/laomou/lm-flow/releases/tag/v0.3.0
[0.2.0]: https://github.com/laomou/lm-flow/releases/tag/v0.2.0
[0.1.1]: https://github.com/laomou/lm-flow/releases/tag/v0.1.1
[0.1.0]: https://pypi.org/project/lm-lmflow/0.1.0/
