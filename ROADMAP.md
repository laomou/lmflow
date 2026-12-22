# LMFlow Roadmap

This roadmap defines where **lm-flow** is headed from `v0.5.0` through `v0.8.x`, which architectural boundaries stay fixed, how platforms and backends are tiered, and where external contributors can make the highest impact.

## Product Thesis

LMFlow is a **lightweight, Bazel-free, cross-language dataflow-graph engine** built around a pure-Rust scheduler and a single stable C ABI (`lmflow/flow.h`).

The project focuses on a dual-track wedge:

1. **Core Product — Edge & Real-Time Multimodal / AI Inference Pipelines**
   - Prototype fast in Python (`@lmflow.kernel`, NumPy zero-copy, `run_async`, `KernelRunner`) and deploy the **same declarative YAML graph** natively in C++, CLI, or mobile/embedded hosts without carrying a Python runtime or a Bazel build tree.
   - Put hard real-time plumbing in the engine instead of user glue code: timestamp alignment, bounded queues and backpressure, lossy `fixed_size` drop-oldest, deadline-bounded `batch`, multi-rate `sticky_inputs`, cooperative 1-to-N streaming (`continue_streaming`), `rate` pacing, `on_error: skip`, `type: route` confidence branching, and inline `block` fusion.
2. **Developer & Agent Accelerator — Zero-Friction Distribution & Introspection Loop**
   - Make graphs and plugins machine-discoverable, installable in seconds, and self-diagnosable (`lmflow plugin`, `lmflow check-config --json`, static contract introspection, live `--ui` inspector, Chrome Trace, and diagnostic DOT) so both human engineers and coding agents can author, verify, run, and tune real multimodal pipelines deterministically.

---

## Architectural Guardrails

- **Core ABI v6 & Plugin ABI v3 stability (`0.5.x` – `0.8.x`):** Core ABI v6 and Plugin ABI v3 remain strictly backwards-compatible (additive-only extensions via versioned C API additions and `LMFlowKernelPluginApi.struct_size`). Plugins compiled against `v0.5–v0.7` continue loading without recompilation; any breaking ABI cleanup (if ever required) is deferred to `v1.0.0`.
- **Lean core & zero-async CLI:** `lmflow-core` takes no network/HTTP dependencies. `lmflow-cli` stays free of async runtimes (`tokio`/`axum`): live `--ui` uses `std::net::TcpListener` with a single embedded zero-CDN page, and `lmflow plugin` uses minimal synchronous pure-Rust crates exclusively inside `lmflow-cli`.
- **Thin core, out-of-tree heavy plugins:** The main repository keeps the pure-Rust core, C/C++ SDK headers, Python bindings, CLI, minimal zero-dependency plugins (`plugins/`), FFmpeg plugins, and GPU/OpenCV adapters. Heavy ML runtimes (`lmflow-onnx`, `lmflow-ncnn`, `lmflow-whisper`, `lmflow-llama`) live **out-of-tree** as Plugin ABI v3 shared/static libraries so contributors never need to compile the full monorepo to build or ship kernels.
- **Plugin authoring as the primary contributor runway:** Writing an out-of-tree kernel plugin with `KernelRunner` tests and the `lmflow-dev` skill is the fastest, lowest-friction way to contribute to LMFlow.
- **Dual agent skill split:**
  - `lmflow` (`.agents/skills/lmflow/`) stays compact and focused on authoring, validating, running, and profiling YAML graphs with the CLI.
  - `lmflow-dev` (`.agents/skills/lmflow-dev/`) focuses on authoring Rust/C++/Python kernels, `KernelRunner` testing, Plugin ABI v3 verification, and out-of-tree packaging.

---

## Platform & Backend Support Tiers

To maintain high reliability with a lean core team and give contributors clear ownership opportunities, platforms and backends are explicitly tiered (see [`docs/support-tiers.md`](docs/support-tiers.md) for the full artifact and CI matrix):

| Tier | Scope | Maintenance Commitment |
|---|---|---|
| **Tier 1 (Primary)** | **Linux** (`x86_64`, `aarch64` SDK), **macOS** (`arm64`), and **Android (`arm64-v8a`)** — Rust core, C/C++ SDK, Python wheels (desktop), CLI, bundled base/image + FFmpeg 7.x plugins, OpenCV & Vulkan adapters, and CI-verified Android CameraX / NCNN YOLOv8n real-time APKs | Full CI coverage, first-class docs, flagship demos, release artifacts, and reproducible benchmarks |
| **Tier 2 (Community / CI Baseline)** | Windows full media packaging, OpenCL adapter, iOS / HarmonyOS real-camera & inference demos | Existing CI build and core/contract regressions kept green; deeper demos, packaging, and device-specific optimizations tracked as `help wanted` community contributions |

---

## Active Milestones (`v0.8.x`)

Live progress is tracked in [GitHub Milestones](https://github.com/lmflow-ai/lmflow/milestones).

### Milestone 5: [v0.8.0 — Multimodal Runtime & Zero-Friction Ecosystem](https://github.com/lmflow-ai/lmflow/milestone/5) *(Completed)*

Upgrade LMFlow from single-model real-time pipelines into a **zero-friction edge multimodal AI runtime** ("See + Hear + Think" in one YAML) with zero ABI v6/v3 breakage. Executed in four sequential steps:

1. **Step 1 — Core Scheduler v2** ([#579](https://github.com/lmflow-ai/lmflow/issues/579)):
   - **Port-level `sticky_inputs`:** orthogonal to `input_policy` (`sync` / `fixed_size` / `batch` / `sync_set`); capacity-1 latest-value register that clones zero-copy without clearing on read, never blocks readiness/termination (optional `require_initial`), and forbids cycles (use `back_edges` for cycles).
   - **Deadline-bounded micro-batching (`Batch { size, max_wait_ms }`):** reuses `ThreadPoolExecutor`'s delayed wake queue to flush partial batches on deadline; rejects `max_wait_ms > 0` at graph build time on `DelegatingExecutor`.
   - **Cooperative streaming continuation (`lmflow_ctx_request_continue` / `ctx.continue_streaming()`):** strictly additive Core ABI v6 hook letting a kernel emit one token or chunk per `Process()` call and immediately continue on the active input for millisecond TTFT, with monotonic output timestamps (`max(prompt_ts, last_emitted_ts + 1)`) and correlation metadata (`request_ts`, `token_index`, `is_final`).
2. **Step 2 — Prebuilt Plugin Ecosystem, CLI Manager & Live Inspector** ([#580](https://github.com/lmflow-ai/lmflow/issues/580), [#581](https://github.com/lmflow-ai/lmflow/issues/581), [#582](https://github.com/lmflow-ai/lmflow/issues/582)):
   - Publish prebuilt tagged Releases (`linux-x86_64`, `macos-arm64`, `android-arm64`, `SHA256SUMS.txt`) for `lmflow-onnx`, `lmflow-ncnn`, and `lmflow-whisper`, indexed in a static `plugins.json` hosted on GitHub Pages.
   - Add `lmflow plugin install / list / verify / remove` (short registry names and direct `github:owner/repo@tag`, mandatory SHA-256 + ABI probe, stored in `$LMFLOW_PLUGIN_HOME` with `manifest.json`, scanned after `<exe-dir>/kernels/` and `LMFLOW_KERNEL_PATH`; never scans CWD and never downloads implicitly during `lmflow run`).
   - Add read-only live web inspector `lmflow run --ui [addr]` (default `127.0.0.1:8080`, stdlib `TcpListener`, embedded zero-CDN HTML/SVG/JS) serving `/`, `/api/snapshot`, `/api/trace`, and `/metrics`.
3. **Step 3 — `lmflow-llama` & Flagship "See + Hear + Think" Demo** ([#583](https://github.com/lmflow-ai/lmflow/issues/583)):
   - Ship out-of-tree `lmflow-ai/lmflow-llama` wrapping `llama.cpp` (GGUF text LLM + `mtmd` VLM via optional `mmproj_path`, `stream_mode: "token" | "complete"`, `Graph::reset()` weight/context reuse, plus `PromptTemplate`) with CPU / Metal / Vulkan support, CI (`linux-x86_64`, `macos-arm64`, `android-arm64` static), and prebuilt Release.
   - Deliver a single-YAML real-time multimodal demo joining `YOLOv8n` (`lmflow-ncnn`) + `Silero VAD + Whisper` (`lmflow-whisper`) via `sticky_inputs` + `PromptTemplate` -> streaming `LlamaGenerate` (`lmflow-llama`), reproducible via `lmflow plugin install` and observable in `--ui`.
4. **Step 4 — Release Readiness & Tier 1 Graduation** ([#584](https://github.com/lmflow-ai/lmflow/issues/584)):
   - Graduate Android `arm64-v8a` to Tier 1, refresh bilingual docs, portal, and `lmflow` / `lmflow-dev` skills, and publish `v0.8.0` across GitHub Releases, PyPI, and crates.io.

**Exit criteria:** Any user can install official plugins in seconds via `lmflow plugin install`, execute the single-YAML "See + Hear + Think" multimodal graph with low-TTFT token streaming, and inspect live queue/latency telemetry in `lmflow run --ui`.

### Milestone 6: [v0.8.x — Zero-Copy GPU, Mobile SDK & v1.0 Gate](https://github.com/lmflow-ai/lmflow/milestone/6)

Deepen hardware zero-copy efficiency, mobile integration ergonomics, and long-term reliability ahead of `v1.0.0`:

- **Cross-plugin zero-copy `GpuBuffer` / `HardwareFrame` contract** ([#585](https://github.com/lmflow-ai/lmflow/issues/585)): additive stable packet contract (`AHardwareBuffer`, `DMABUF`, `IOSurface`, `VkImage`/`VkBuffer` with explicit sync fences) eliminating CPU bounce copies across Android CameraX -> Vulkan -> NCNN and Linux FFmpeg HW decode -> Vulkan -> ONNX/NCNN.
- **First-class mobile SDK packaging** ([#586](https://github.com/lmflow-ai/lmflow/issues/586)): 1-line **Android Prefab AAR** (C++ headers + `arm64-v8a` libs + thin Kotlin wrapper) and **Apple XCFramework** (`ios-arm64`, `ios-arm64-simulator`, `macos-arm64`, SwiftPM).
- **Zero-downtime runtime control plane** ([#587](https://github.com/lmflow-ai/lmflow/issues/587)): additive live parameter/option updates (thresholds, ROI, route toggles) without tearing down and rebuilding running real-time graphs.
- **Production qualification & fuzz/benchmark gate** ([#534](https://github.com/lmflow-ai/lmflow/issues/534)): YAML/RTSP/FFmpeg fuzz corpus, PR-level benchmark regression tracking, and desktop GPU hardware qualification closing out the pre-`v1.0.0` checklist.

---

## Completed Milestones (`v0.5.0` – `v0.7.0`)

- **Milestone 1 — [v0.5.0: Stable Core & ABI v6 Baseline](https://github.com/lmflow-ai/lmflow/milestone/1)** *(Completed)*: Locked Core ABI v6 / Plugin ABI v3, closed audit trackers (#237/#238/#276), added contributor foundations (#523), and published `v0.5.0` across crates.io, PyPI, and GitHub Releases (#524).
- **Milestone 2 — [v0.5.1: Agent & CLI Introspection Loop](https://github.com/lmflow-ai/lmflow/milestone/2)** *(Completed)*: Shipped CLI `--trace` / `--diag-dot` (#525), static contract probing via `lmflow kernels --json --contracts` (#526), and dual agent skills `lmflow` + `lmflow-dev` (#527).
- **Milestone 3 — [v0.6.0: Out-of-Tree Plugin Ecosystem & ONNX Vision Benchmark](https://github.com/lmflow-ai/lmflow/milestone/3)** *(Completed)*: Published `lmflow-ai/lmflow-plugin-template` (#528) and flagship `lmflow-ai/lmflow-onnx` real-time vision benchmark proving Python-to-native same-YAML parity (#529).
- **Milestone 4 — [v0.6.x – v0.7.0: Community Launch, Domain Plugins & Mobile Verification](https://github.com/lmflow-ai/lmflow/milestone/4)** *(Completed)*: Launched zero-dependency docs portal & engineering deep dive (#530), shipped in-repo `lmflow-jsonl` / `lmflow-image` / `lmflow-rtsp`, OpenCL kernels, Windows FFmpeg MSVC support, Prometheus metrics, Docker/systemd deployment, out-of-tree `lmflow-ai/lmflow-whisper` & `lmflow-ai/lmflow-ncnn`, and CI + physical-device Android `arm64-v8a` verification (CameraX, YOLOv8n 30 FPS Vulkan/CPU APK, Mali Vulkan/OpenCL, Whisper).

---

## Explicit Non-Goals

To stay fast, deterministic, and maintainable, LMFlow explicitly avoids:

- **Distributed / multi-process cluster orchestration** — LMFlow is a single-process, multi-threaded embedded dataflow engine (see [`docs/design.md`](docs/design.md)).
- **Bundling heavy ML runtimes into the core repository** — inference backends belong in out-of-tree plugins speaking Plugin ABI v3.
- **Breaking Core ABI v6 during `0.5.x` – `0.8.x`** — binary stability is a prerequisite for a healthy external plugin ecosystem.
- **Pulling async runtimes (`tokio`/`axum`) or implicit network calls on `lmflow run` into the CLI** — runtime execution stays deterministic, lean, and offline-safe.
