# LMFlow Roadmap

This roadmap defines where **lm-flow** is headed from `v0.5.0` through `v0.11.x` (ahead of `v1.0.0`), which architectural boundaries stay fixed, how platforms and backends are tiered, and where external contributors can make the highest impact.

## Product Thesis

LMFlow is a **lightweight, Bazel-free, cross-language dataflow-graph engine** built around a pure-Rust scheduler and a single stable C ABI (`lmflow/flow.h`).

The project focuses on a dual-track wedge:

1. **Core Product — Edge & Real-Time Multimodal / AI Inference Pipelines**
   - Prototype fast in Python (`@lmflow.kernel`, NumPy/DLPack zero-copy, `run_async`, `KernelRunner`) and deploy the **same declarative YAML graph** natively in C++, CLI, or mobile/embedded hosts without carrying a Python runtime or a Bazel build tree.
   - Put hard real-time plumbing in the engine instead of user glue code: timestamp alignment, bounded queues and backpressure, lossy `fixed_size` drop-oldest, deadline-bounded `batch`, multi-rate `sticky_inputs`, cooperative 1-to-N streaming (`continue_streaming`), `rate` pacing, `on_error: skip`, `type: route` confidence branching, inline `block` fusion, and zero-downtime live option updates.
2. **Developer & Agent Accelerator — Zero-Friction Distribution & Introspection Loop**
   - Make graphs and plugins machine-discoverable, installable in seconds, and self-diagnosable (`lmflow plugin`, `lmflow check-config --json`, static contract introspection, live `--ui` inspector, Chrome Trace, diagnostic DOT, and deterministic packet replay) so both human engineers and coding agents can author, verify, run, and tune real multimodal pipelines deterministically.

---

## Architectural Guardrails

- **Core ABI v6 & Plugin ABI v3 stability (`0.5.x` – `0.11.x`):** Core ABI v6 and Plugin ABI v3 remain strictly backwards-compatible (additive-only extensions via versioned C API additions and `LMFlowKernelPluginApi.struct_size`). Plugins compiled against `v0.5–v0.8` continue loading without recompilation; any breaking ABI cleanup (if ever required) is deferred to `v1.0.0`.
- **Lean core & zero-async CLI:** `lmflow-core` takes no network/HTTP dependencies. `lmflow-cli` stays free of async runtimes (`tokio`/`axum`): live `--ui` uses `std::net::TcpListener` with a single embedded zero-CDN page (strictly read-only by default; any future live control requires explicit opt-in), and `lmflow plugin` uses minimal synchronous pure-Rust crates exclusively inside `lmflow-cli`.
- **Thin core, out-of-tree heavy plugins:** The main repository keeps the pure-Rust core, C/C++ SDK headers, Python bindings, CLI, minimal zero-dependency plugins (`plugins/`), FFmpeg plugins, and GPU/OpenCV adapters. Heavy ML runtimes (`lmflow-onnx`, `lmflow-ncnn`, `lmflow-whisper`, `lmflow-llama`, `lmflow-tts`) live **out-of-tree** as Plugin ABI v3 shared/static libraries so contributors never need to compile the full monorepo to build or ship kernels.
- **Plugin authoring as the primary contributor runway:** Writing an out-of-tree kernel plugin with `KernelRunner` tests and the `lmflow-dev` skill is the fastest, lowest-friction way to contribute to LMFlow.
- **Dual agent skill split:**
  - `lmflow` (`.agents/skills/lmflow/`) stays compact and focused on authoring, validating, running, and profiling YAML graphs with the CLI.
  - `lmflow-dev` (`.agents/skills/lmflow-dev/`) focuses on authoring Rust/C++/Python kernels, `KernelRunner` testing, Plugin ABI v3 verification, and out-of-tree packaging.

---

## Platform & Backend Support Tiers

To maintain high reliability with a lean core team and give contributors clear ownership opportunities, platforms and backends are explicitly tiered (see [`docs/support-tiers.md`](docs/support-tiers.md) for the full artifact and CI matrix):

| Tier | Scope | Maintenance Commitment |
|---|---|---|
| **Tier 1 (Primary)** | **Linux** (`x86_64`, `aarch64` SDK), **macOS** (`arm64`), and **Android (`arm64-v8a`)** — Rust core, C/C++ SDK, Python wheels (desktop), CLI, bundled base/image + FFmpeg 7.x plugins, OpenCV & Vulkan adapters, and CI-verified Android Prefab AAR / CameraX / NCNN YOLOv8n real-time APKs | Full CI coverage, first-class docs, flagship demos, release artifacts, and reproducible benchmarks |
| **Tier 2 (Community / CI Baseline)** | Windows full media packaging, OpenCL adapter, iOS / HarmonyOS real-camera & inference demos | Existing CI build and core/contract regressions kept green; deeper demos, packaging, and device-specific optimizations tracked as `help wanted` community contributions |

---

## Active Milestones (`v0.9.0` – `v0.11.0`)

Live progress is tracked in [GitHub Milestones](https://github.com/lmflow-ai/lmflow/milestones).

### Milestone 6: [v0.9.0 — Zero-Copy GPU, Mobile SDK, Control Plane & Unified Plugin Host](https://github.com/lmflow-ai/lmflow/milestone/6) *(Release Closeout)*

Package the major post-`v0.8.0` runtime and mobile capabilities into an additive `v0.9.0` release:

- **Completed on `main`:**
  - **Cross-plugin zero-copy `LMFlowGpuBuffer` contract** ([#585](https://github.com/lmflow-ai/lmflow/issues/585), [#594](https://github.com/lmflow-ai/lmflow/pull/594)): additive `lmflow.gpu.Buffer` packet contract (`AHardwareBuffer`, `DMABUF`, `IOSurface`, `VkImage`/`VkBuffer`, `cl_mem`), Vulkan/OpenCL zero-copy bridges, and `VideoDecodeHw`.
  - **First-class mobile SDK packaging** ([#586](https://github.com/lmflow-ai/lmflow/issues/586), [#596](https://github.com/lmflow-ai/lmflow/pull/596)): 1-line **Android Prefab AAR** (`io.github.lmflow-ai:lmflow-android`, `stl: "none"`, 16 KB aligned, Kotlin SDK) and **Apple `CLmFlow.xcframework`** (`ios-arm64`, `ios-arm64-simulator`, `macos-arm64`, SwiftPM).
  - **Zero-downtime runtime control plane** ([#587](https://github.com/lmflow-ai/lmflow/issues/587), [#597](https://github.com/lmflow-ai/lmflow/pull/597)): additive live node option updates (`merge-patch`, `replace`, scheduled `effective_ts`, atomic rollback) and live `route` rule switching without graph teardown.
  - **Core architecture deepening & unified `plugin_host`** ([#598](https://github.com/lmflow-ai/lmflow/pull/598), [#599](https://github.com/lmflow-ai/lmflow/pull/599)): unified Plugin ABI v3 loader in `lmflow-core` with additive C/C++/Rust `lmflow_load_plugin` / `lmflow_verify_plugin` APIs shared by CLI, Python, and native hosts.
- **Remaining for `v0.9.0`:**
  - **Mobile SDK API parity** ([#600](https://github.com/lmflow-ai/lmflow/issues/600)): expose `updateNodeOptions` / `nodeOptionsJson` and `loadPlugin` / `verifyPlugin` in Android Kotlin and Apple Swift SDKs.
  - **Release readiness & companion GPU plugin releases** ([#601](https://github.com/lmflow-ai/lmflow/issues/601)): version bump to `0.9.0`, `CHANGELOG.md` completion, `release.yml` dry-run verifying Android AAR & Apple XCFramework, `v0.9.0` publish, plus releasing `lmflow-onnx` (`v0.7.0`) and `lmflow-ncnn` (`v0.2.0`) with their merged `LMFlowGpuBuffer` support and updating `docs/web/plugins.json`.

**Exit criteria:** `v0.9.0` ships cleanly across GitHub Releases (native SDKs, Android Prefab AAR, Apple XCFramework, `SHA256SUMS.txt`), PyPI, and crates.io, with mobile SDKs covering the live control plane and unified plugin loader and `plugins.json` indexing the GPU-enabled `onnx`/`ncnn` releases.

### Milestone 7: [v0.10.0 — Live Control UI, End-to-End GPU Zero-Copy & Full-Platform Distribution](https://github.com/lmflow-ai/lmflow/milestone/7)

Turn the core runtime infrastructure into zero-friction end-to-end developer and edge deployment workflows:

- **Opt-in live control panel (`lmflow run --ui-control`)** ([#602](https://github.com/lmflow-ai/lmflow/issues/602)): preserve `--ui` as strictly read-only (`405`) by default; add explicit loopback-scoped `--ui-control` exposing `GET/POST /api/nodes/<name>/options` and an embedded node editor for live threshold/ROI/`route` tuning with rollback diagnostics.
- **End-to-end `LMFlowGpuBuffer` zero-copy loop & benchmarks** ([#603](https://github.com/lmflow-ai/lmflow/issues/603)): add `LMFlowGpuBuffer` VLM (`mtmd`) input to `lmflow-llama` and publish reproducible before/after zero-copy benchmarks for Linux (`VideoDecodeHw -> Vulkan -> OnnxDetect`) and Android (`CameraX -> Vulkan -> NcnnInfer`).
- **Linux `aarch64` & Windows `x64` prebuilt distribution** ([#604](https://github.com/lmflow-ai/lmflow/issues/604)): ship `manylinux_2_28_aarch64` and Windows `win_amd64` PyPI wheels, prebuilt Windows native SDKs, and `linux-aarch64` / `windows-x86_64` official plugin packages in `plugins.json`.
- **One-line installation channels** ([#605](https://github.com/lmflow-ai/lmflow/issues/605)): checksum-verified CLI install scripts + Homebrew tap, automated Android Maven Central publishing for `io.github.lmflow-ai:lmflow-android`, and tag-pinned SwiftPM release references for Xcode.

**Exit criteria:** Edge ARM Linux and Windows users can install `pylmflow`, the CLI, and official plugins without compiling from source; mobile apps integrate via 1-line Maven Central / SwiftPM dependencies; live `--ui-control` tuning and end-to-end GPU zero-copy benchmarks are reproducible from docs.

### Milestone 8: [v0.11.0 — Full-Duplex Multimodal (TTS), Deterministic Replay & Python DLPack](https://github.com/lmflow-ai/lmflow/milestone/8)

Complete the real-time local multimodal loop and deepen day-2 engineering workflows:

- **Streaming TTS (`lmflow-tts`), real-time output sinks & "See + Hear + Think + Speak"** ([#606](https://github.com/lmflow-ai/lmflow/issues/606)): ship out-of-tree streaming TTS over `continue_streaming`, lightweight real-time audio/preview sinks, and a single-YAML full-duplex voice+vision assistant with `sticky_inputs` visual context and `update_node_options` barge-in interruption.
- **Deterministic multi-port packet record & offline replay (`lmflow-record`)** ([#607](https://github.com/lmflow-ai/lmflow/issues/607)): compact self-describing recording format + `PacketRecorder`/`PacketReplayer` plugin preserving exact timestamps, metadata, and payloads with a golden-output diff harness to turn field failures into deterministic CI tests.
- **Python DLPack (`__dlpack__`) zero-copy interop** ([#608](https://github.com/lmflow-ai/lmflow/issues/608)): zero-copy `__dlpack__` / `__dlpack_device__` / `from_dlpack` bridge for `Buffer` and `LMFlowGpuBuffer` connecting PyTorch, JAX, and CuPy directly into LMFlow Python graphs without adding mandatory ML framework build dependencies.

**Exit criteria:** Users can run the single-YAML full-duplex "See + Hear + Think + Speak" pipeline via `lmflow plugin install`, capture and deterministically replay multi-stream sessions in CI, and exchange tensors zero-copy between PyTorch/JAX/CuPy and LMFlow via DLPack.

### Ongoing Pre-`v1.0.0` Qualification Gate

- **Production qualification, fuzz corpus & cross-framework benchmarks** ([#534](https://github.com/lmflow-ai/lmflow/issues/534)): YAML/RTSP/FFmpeg fuzz corpus, PR-level performance regression tracking, cross-framework benchmarks, and physical GPU/camera/mobile hardware qualification closing out the pre-`v1.0.0` checklist.

---

## Completed Milestones (`v0.5.0` – `v0.8.0`)

- **Milestone 1 — [v0.5.0: Stable Core & ABI v6 Baseline](https://github.com/lmflow-ai/lmflow/milestone/1)** *(Completed)*: Locked Core ABI v6 / Plugin ABI v3, closed audit trackers (#237/#238/#276), added contributor foundations (#523), and published `v0.5.0` across crates.io, PyPI, and GitHub Releases (#524).
- **Milestone 2 — [v0.5.1: Agent & CLI Introspection Loop](https://github.com/lmflow-ai/lmflow/milestone/2)** *(Completed)*: Shipped CLI `--trace` / `--diag-dot` (#525), static contract probing via `lmflow kernels --json --contracts` (#526), and dual agent skills `lmflow` + `lmflow-dev` (#527).
- **Milestone 3 — [v0.6.0: Out-of-Tree Plugin Ecosystem & ONNX Vision Benchmark](https://github.com/lmflow-ai/lmflow/milestone/3)** *(Completed)*: Published `lmflow-ai/lmflow-plugin-template` (#528) and flagship `lmflow-ai/lmflow-onnx` real-time vision benchmark proving Python-to-native same-YAML parity (#529).
- **Milestone 4 — [v0.6.x – v0.7.0: Community Launch, Domain Plugins & Mobile Verification](https://github.com/lmflow-ai/lmflow/milestone/4)** *(Completed)*: Launched zero-dependency docs portal & engineering deep dive (#530), shipped in-repo `lmflow-jsonl` / `lmflow-image` / `lmflow-rtsp`, OpenCL kernels, Windows FFmpeg MSVC support, Prometheus metrics, Docker/systemd deployment, out-of-tree `lmflow-ai/lmflow-whisper` & `lmflow-ai/lmflow-ncnn`, and CI + physical-device Android `arm64-v8a` verification (CameraX, YOLOv8n 30 FPS Vulkan/CPU APK, Mali Vulkan/OpenCL, Whisper).
- **Milestone 5 — [v0.8.0: Multimodal Runtime & Zero-Friction Ecosystem](https://github.com/lmflow-ai/lmflow/milestone/5)** *(Completed)*: Shipped Core Scheduler v2 (`sticky_inputs`, deadline-bounded `batch(max_wait_ms)`, cooperative `continue_streaming`, #579/#589), prebuilt official plugins + static `plugins.json` catalog (#580), CLI plugin manager `lmflow plugin` (#581/#590), read-only live Web Inspector `lmflow run --ui` (#582/#591), out-of-tree `lmflow-ai/lmflow-llama` + "See + Hear + Think" multimodal demo (#583), and Android `arm64-v8a` Tier 1 graduation (#584/#588).

---

## Explicit Non-Goals

To stay fast, deterministic, and maintainable, LMFlow explicitly avoids:

- **Distributed / multi-process cluster orchestration** — LMFlow is a single-process, multi-threaded embedded dataflow engine (see [`docs/design.md`](docs/design.md)).
- **Bundling heavy ML runtimes into the core repository** — inference backends belong in out-of-tree plugins speaking Plugin ABI v3.
- **Breaking Core ABI v6 during `0.5.x` – `0.11.x`** — binary stability is a prerequisite for a healthy external plugin ecosystem.
- **Pulling async runtimes (`tokio`/`axum`) or implicit network calls on `lmflow run` into the CLI** — runtime execution stays deterministic, lean, and offline-safe.
