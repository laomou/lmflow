# LMFlow Roadmap

This roadmap defines where **lm-flow** is headed from `v0.5.0` through `v0.11.x` (ahead of `v1.0.0`), which architectural boundaries stay fixed, how platforms and backends are tiered, and where external contributors can make the highest impact.

## Product Thesis

LMFlow is a **lightweight, cross-language real-time dataflow-graph engine** built around a pure-Rust scheduler and a single stable C ABI (`lmflow/flow.h`).

The project focuses on a dual-track wedge:

1. **Core Product — Edge & Real-Time Multimodal / AI Inference Pipelines**
   - Prototype fast in Python (`@lmflow.kernel`, NumPy/DLPack zero-copy, `run_async`, `KernelRunner`) and deploy the **same declarative YAML graph** natively in C++, CLI, or mobile/embedded hosts using standard CMake/Cargo tooling and zero Python runtime on the target device.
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
| **Tier 1 (Primary)** | **Linux** (`x86_64`, `aarch64`), **macOS** (`arm64`), **Windows** (`x64` SDK & wheels), and **Android (`arm64-v8a`)** — Rust core, C/C++ SDK, Python wheels, CLI, bundled base/image + FFmpeg 7.x plugins, OpenCV & Vulkan adapters, and CI-verified Android Prefab AAR / CameraX / NCNN YOLOv8n real-time APKs | Full CI coverage, first-class docs, flagship demos, release artifacts, and reproducible benchmarks |
| **Tier 2 (Community / CI Baseline)** | Windows companion plugin packaging & hardware capture, OpenCL adapter, iOS (`CLmFlow.xcframework` / SwiftPM) & HarmonyOS real-camera/inference demos | Existing CI build and core/contract regressions kept green; deeper demos, packaging, and device-specific optimizations tracked as `help wanted` community contributions |

---

## Active Milestones (`v0.10.0` – `v0.11.0`)

Live progress is tracked in [GitHub Milestones](https://github.com/lmflow-ai/lmflow/milestones).

### Milestone 7: [v0.10.0 — Live Control UI, End-to-End GPU Zero-Copy & Full-Platform Distribution](https://github.com/lmflow-ai/lmflow/milestone/7) *(Feature Complete on `main`, Awaiting Release Cut)*

- **Completed on `main`:**
  - **Opt-in live control panel (`lmflow run --ui-control`)** ([#602](https://github.com/lmflow-ai/lmflow/issues/602), [#611](https://github.com/lmflow-ai/lmflow/pull/611)): keeps `--ui` strictly read-only (`405`) by default; adds loopback-scoped `--ui-control` (with optional `--ui-control-token`) exposing `GET/POST /api/nodes/<name>/options` and an embedded node/route editor with atomic rollback diagnostics.
  - **End-to-end `LMFlowGpuBuffer` zero-copy loop & real-silicon benchmarks** ([#603](https://github.com/lmflow-ai/lmflow/issues/603), [#613](https://github.com/lmflow-ai/lmflow/pull/613), `lmflow-llama#1`): true zero-copy Vulkan `Image::Borrow` handoff, `LMFlowGpuBuffer` VLM (`mtmd`) input in `lmflow-llama`, and reproducible real-silicon GPU benchmarks in [`docs/benchmarks/gpu-zero-copy.md`](docs/benchmarks/gpu-zero-copy.md).
  - **One-line installation channels** ([#605](https://github.com/lmflow-ai/lmflow/issues/605), [#615](https://github.com/lmflow-ai/lmflow/pull/615)): SHA-256 verified `install.sh` / `install.ps1`, Homebrew tap workflow, Android Maven Central publishing pipeline, tag-pinned SwiftPM references, and symlink-safe plugin discovery ([`docs/installation.md`](docs/installation.md)).
  - **Core `linux-aarch64` & `windows-x64` release pipelines + 5 companion plugins** ([#604](https://github.com/lmflow-ai/lmflow/issues/604), [#614](https://github.com/lmflow-ai/lmflow/pull/614)): native `manylinux_2_28_aarch64` & `win_amd64` PyPI wheels and prebuilt `windows-x86_64` / `windows-x86_64-ffmpeg` SDK zips wired in `release.yml`; all 5 official companion plugins (`lmflow-onnx v0.7.1`, `lmflow-ncnn v0.2.1`, `lmflow-whisper v0.7.2`, `lmflow-llama v0.2.1`, `lmflow-tts v0.1.2`) published with `linux-x86_64`, `linux-aarch64`, `macos-arm64`, and `windows-x86_64` bundles in `docs/web/plugins.json`.
- **Remaining for `v0.10.0` release cut:**
  - Tag `v0.10.0` on `lmflow-ai/lmflow` to publish prebuilt `linux-aarch64` / `win_amd64` wheels and `windows-x86_64` SDK zips ([#604](https://github.com/lmflow-ai/lmflow/issues/604)).

### Milestone 8: [v0.11.0 — Full-Duplex Multimodal (TTS), Deterministic Replay & Python DLPack](https://github.com/lmflow-ai/lmflow/milestone/8) *(Feature Complete on `main`)*

- **Completed on `main`:**
  - **Streaming TTS (`lmflow-tts`), real-time output sinks & "See + Hear + Think + Speak"** ([#606](https://github.com/lmflow-ai/lmflow/issues/606), [#618](https://github.com/lmflow-ai/lmflow/pull/618), [`lmflow-tts v0.1.1`](https://github.com/lmflow-ai/lmflow-tts)): mid-stream barge-in in `lmflow-core`, `plugins/lmflow-realtime-sinks`, out-of-tree `lmflow-tts` plugin (indexed in `plugins.json`), and the single-YAML full-duplex voice+vision assistant ([`docs/demos/voice-assistant.md`](docs/demos/voice-assistant.md)).
  - **Deterministic multi-port packet record & offline replay (`lmflow-record`)** ([#607](https://github.com/lmflow-ai/lmflow/issues/607), [#617](https://github.com/lmflow-ai/lmflow/pull/617)): `LMREC01` format, `PacketRecorder`/`PacketReplayer`, `lmflow_packet_from_custom`, and `lmflow-record-diff` golden diff harness.
  - **Python DLPack (`__dlpack__`) zero-copy interop** ([#608](https://github.com/lmflow-ai/lmflow/issues/608), [#616](https://github.com/lmflow-ai/lmflow/pull/616)): zero-copy DLPack v0.8/v1.0 `__dlpack__` / `__dlpack_device__` / `from_dlpack` / `from_dlpack_gpu` bridge for PyTorch, JAX, and CuPy with zero extra build dependencies.

### Ongoing Pre-`v1.0.0` Qualification Gate

- **Production qualification, fuzz corpus & cross-framework benchmarks** ([#534](https://github.com/lmflow-ai/lmflow/issues/534)): YAML/RTSP/FFmpeg malformed fuzz corpus, noise-calibrated multi-platform benchmark campaign, sanitizer gate review, and physical GPU/camera/mobile hardware qualification closing out the pre-`v1.0.0` checklist.

---

## Completed Milestones (`v0.5.0` – `v0.9.0`)

- **Milestone 1 — [v0.5.0: Stable Core & ABI v6 Baseline](https://github.com/lmflow-ai/lmflow/milestone/1)** *(Completed)*: Locked Core ABI v6 / Plugin ABI v3, closed audit trackers (#237/#238/#276), added contributor foundations (#523), and published `v0.5.0` across crates.io, PyPI, and GitHub Releases (#524).
- **Milestone 2 — [v0.5.1: Agent & CLI Introspection Loop](https://github.com/lmflow-ai/lmflow/milestone/2)** *(Completed)*: Shipped CLI `--trace` / `--diag-dot` (#525), static contract probing via `lmflow kernels --json --contracts` (#526), and dual agent skills `lmflow` + `lmflow-dev` (#527).
- **Milestone 3 — [v0.6.0: Out-of-Tree Plugin Ecosystem & ONNX Vision Benchmark](https://github.com/lmflow-ai/lmflow/milestone/3)** *(Completed)*: Published `lmflow-ai/lmflow-plugin-template` (#528) and flagship `lmflow-ai/lmflow-onnx` real-time vision benchmark proving Python-to-native same-YAML parity (#529).
- **Milestone 4 — [v0.6.x – v0.7.0: Community Launch, Domain Plugins & Mobile Verification](https://github.com/lmflow-ai/lmflow/milestone/4)** *(Completed)*: Launched zero-dependency docs portal & engineering deep dive (#530), shipped in-repo `lmflow-jsonl` / `lmflow-image` / `lmflow-rtsp`, OpenCL kernels, Windows FFmpeg MSVC support, Prometheus metrics, Docker/systemd deployment, out-of-tree `lmflow-ai/lmflow-whisper` & `lmflow-ai/lmflow-ncnn`, and CI + physical-device Android `arm64-v8a` verification (CameraX, YOLOv8n 30 FPS Vulkan/CPU APK, Mali Vulkan/OpenCL, Whisper).
- **Milestone 5 — [v0.8.0: Multimodal Runtime & Zero-Friction Ecosystem](https://github.com/lmflow-ai/lmflow/milestone/5)** *(Completed)*: Shipped Core Scheduler v2 (`sticky_inputs`, deadline-bounded `batch(max_wait_ms)`, cooperative `continue_streaming`, #579/#589), prebuilt official plugins + static `plugins.json` catalog (#580), CLI plugin manager `lmflow plugin` (#581/#590), read-only live Web Inspector `lmflow run --ui` (#582/#591), out-of-tree `lmflow-ai/lmflow-llama` + "See + Hear + Think" multimodal demo (#583), and Android `arm64-v8a` Tier 1 graduation (#584/#588).
- **Milestone 6 — [v0.9.0: Zero-Copy GPU, Mobile SDK, Control Plane & Unified Plugin Host](https://github.com/lmflow-ai/lmflow/milestone/6)** *(Completed)*: Shipped cross-plugin `LMFlowGpuBuffer` zero-copy contract + `VideoDecodeHw` (#585/#594), first-class Android Prefab AAR & Apple `CLmFlow.xcframework` (#586/#596), zero-downtime live control plane (#587/#597), core deepening & unified `plugin_host` (#598/#599), mobile SDK live-options/plugin API parity (#600/#610), `v0.9.0` publish across GitHub Releases, PyPI, and crates.io (#601/#612), and companion plugin registry update indexing `onnx`/`ncnn`/`whisper`/`llama`/`tts` (#620).

---

## Explicit Non-Goals

To stay fast, deterministic, and maintainable, LMFlow explicitly avoids:

- **Distributed / multi-process cluster orchestration** — LMFlow is a single-process, multi-threaded embedded dataflow engine (see [`docs/design.md`](docs/design.md)).
- **Bundling heavy ML runtimes into the core repository** — inference backends belong in out-of-tree plugins speaking Plugin ABI v3.
- **Breaking Core ABI v6 during `0.5.x` – `0.11.x`** — binary stability is a prerequisite for a healthy external plugin ecosystem.
- **Pulling async runtimes (`tokio`/`axum`) or implicit network calls on `lmflow run` into the CLI** — runtime execution stays deterministic, lean, and offline-safe.
