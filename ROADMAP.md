# LMFlow Roadmap

This roadmap defines where **lm-flow** is headed from `v0.5.0` onward, which architectural boundaries stay fixed, how platforms and backends are tiered, and where external contributors can make the highest impact.

## Product Thesis

LMFlow is a **lightweight, Bazel-free, cross-language dataflow-graph engine** built around a pure-Rust scheduler and a single stable C ABI (`lmflow/flow.h`).

Going forward, the project focuses on a dual-track wedge:

1. **Core Product — Edge & Real-Time Multimodal / AI Inference Pipelines**
   - Prototype fast in Python (`@lmflow.kernel`, NumPy zero-copy, `run_async`, `KernelRunner`) and deploy the **same declarative YAML graph** natively in C++, CLI, or embedded hosts without carrying a Python runtime or a Bazel build tree.
   - Put hard real-time plumbing in the engine instead of user glue code: timestamp alignment, bounded queues and backpressure, lossy `fixed_size` drop-oldest, `rate` pacing, `on_error: skip`, `type: route` confidence branching, and inline `block` fusion.
2. **Developer & Agent Accelerator — Introspection & Profiling Closed Loop**
   - Make graphs and plugins machine-discoverable and self-diagnosable (`lmflow check-config --json`, static contract introspection, Chrome Trace, and diagnostic DOT) so both human engineers and coding agents can author, verify, run, and tune real pipelines deterministically.

---

## Architectural Guardrails

- **Core ABI v6 & Plugin ABI v3 freeze (`0.5.x`):** Once `v0.5.0` ships, Core ABI v6 and Plugin ABI v3 are frozen for the entire `0.5.x` line. New capabilities must be strictly additive or live behind higher-level Rust/CLI/plugin seams.
- **Thin core, out-of-tree heavy plugins:** The main repository keeps the pure-Rust core, C/C++ SDK headers, Python bindings, CLI, minimal base/image kernels, and existing adapters. Heavy domain and ML runtimes (such as ONNX Runtime, Whisper/VAD, NCNN/MNN, RTSP/WebRTC) live **out-of-tree** as Plugin ABI v3 shared libraries so contributors never need to compile the full monorepo to build or ship kernels.
- **Plugin authoring as the primary contributor runway:** Writing an out-of-tree kernel plugin with `KernelRunner` tests and a focused agent skill (`lmflow-dev`) is the fastest, lowest-friction way to contribute to LMFlow.
- **Dual agent skill split:**
  - `lmflow` (`.agents/skills/lmflow/`) stays compact and focused on authoring, validating, running, and profiling YAML graphs with the CLI.
  - `lmflow-dev` (`.agents/skills/lmflow-dev/`) focuses on authoring Rust/C++/Python kernels, `KernelRunner` testing, Plugin ABI v3 verification, and out-of-tree packaging.

---

## Platform & Backend Support Tiers

To maintain high reliability with a lean core team and give contributors clear ownership opportunities, platforms and backends are explicitly tiered:

| Tier | Scope | Maintenance Commitment |
|---|---|---|
| **Tier 1 (Primary)** | Linux & macOS desktop (Rust core, C/C++ SDK, Python wheel, CLI, bundled base/image + FFmpeg 7.x plugins, OpenCV & Vulkan adapters) | Full CI coverage, first-class docs, flagship demos, and reproducible benchmarks |
| **Tier 2 (Community / CI Baseline)** | Windows full media packaging, OpenCL adapter, Android / iOS / HarmonyOS real-camera & inference demos | Existing CI build and core/contract regressions kept green; deeper demos, packaging, and device-specific optimizations tracked as `help wanted` community contributions |

---

## Milestones

Live progress is tracked in [GitHub Milestones](https://github.com/lmflow-ai/lmflow/milestones).

### Milestone 1: [v0.5.0 — Stable Core & ABI v6 Baseline](https://github.com/lmflow-ai/lmflow/milestone/1)

Lock down the V6 lifecycle ABI and repository-wide concurrency/memory-safety hardening as a trustworthy baseline before expanding the plugin ecosystem.

- Merge the updated CLI/config agent skill ([PR #522](https://github.com/lmflow-ai/lmflow/pull/522)).
- Add open-source contributor foundations: `CONTRIBUTING.md`, GitHub issue/PR templates, and the Tier 1 / Tier 2 support matrix ([#523](https://github.com/lmflow-ai/lmflow/issues/523)).
- Disposition remaining audit trackers ([#237](https://github.com/lmflow-ai/lmflow/issues/237), [#238](https://github.com/lmflow-ai/lmflow/issues/238), [#276](https://github.com/lmflow-ai/lmflow/issues/276)), finalize the `0.5.x` ABI v6 stability commitment in `CHANGELOG.md`, and publish `v0.5.0` across crates.io, PyPI, and native SDK release archives ([#524](https://github.com/lmflow-ai/lmflow/issues/524)).

**Exit criteria:** Clean `v0.5.0` release across all three distribution channels with a documented ABI v6 freeze for `0.5.x`.

### Milestone 2: [v0.5.1 — Agent & CLI Introspection Loop](https://github.com/lmflow-ai/lmflow/milestone/2)

Close the **discover -> author -> validate -> run -> profile -> tune** loop with zero ABI v6 breakage.

- **CLI profiling exports** ([#525](https://github.com/lmflow-ai/lmflow/issues/525)): add `--trace <path>` (Chrome Trace JSON) and `--diag-dot <path>` (diagnostic DOT) to `lmflow run`, plus structured summary fields in `--json`.
- **Static contract introspection** ([#526](https://github.com/lmflow-ai/lmflow/issues/526)): add a read-only probing mode over existing `GetContract` callbacks and expose `lmflow kernels --json --contracts` so any loaded plugin's port signatures, tags, payload types, and `required_side_packets` are machine-readable.
- **Dual agent skills** ([#527](https://github.com/lmflow-ai/lmflow/issues/527)): upgrade `.agents/skills/lmflow/` to leverage `--contracts` and `--trace / --diag-dot`, and add `.agents/skills/lmflow-dev/` for Rust/C++/Python kernel & plugin authoring.

**Exit criteria:** Any third-party plugin placed in `LMFLOW_KERNEL_PATH` can be discovered, wired, validated, executed, and profiled end-to-end via the CLI without reading C++ source code.

### Milestone 3: [v0.6.0 — Out-of-Tree Plugin Ecosystem & ONNX Vision Benchmark](https://github.com/lmflow-ai/lmflow/milestone/3)

Deliver the concrete developer proof point: 5-minute out-of-tree plugin creation and a flagship real-time vision inference demo.

- **5-minute plugin template ([`lmflow-ai/lmflow-plugin-template`](https://github.com/lmflow-ai/lmflow-plugin-template))** ([#528](https://github.com/lmflow-ai/lmflow/issues/528)): standalone GitHub Template repository built against the prebuilt `v0.5.1+` SDK tarball (`lmflow::plugin`, `lmflow_add_plugin()`, `lmflow::cli`, no monorepo build), including a C++17 kernel, `KernelRunner` test, sample YAML, options doc convention, and CI smoke test.
- **Flagship [`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx) real-time vision pipeline** ([#529](https://github.com/lmflow-ai/lmflow/issues/529)): out-of-tree ONNX Runtime plugin (`OnnxDetect`, `OnnxDrawBoxes`, `OnnxJsonSink`) + end-to-end real-time vision graph (frames -> preprocessing -> ONNX detection -> `type: route` confidence branching -> output), demonstrating Python prototyping (`@lmflow.kernel` + `lmflow.load_plugin()`) and zero-Python native/CLI deployment on the exact same YAML with reproducible 4-arm latency, throughput, RSS, and `--trace` / `--diag-dot` measurements.

**Exit criteria:** Clean-machine walkthrough builds an out-of-tree plugin against released `v0.5.x` SDK artifacts and runs the ONNX real-time vision demo in both Python and native CLI modes.

### Milestone 4: [v0.6.x — Community Launch & Ecosystem Onboarding](https://github.com/lmflow-ai/lmflow/milestone/4)

Open the project to broader community adoption once the flagship demo and contributor runway are verified end-to-end ([#530](https://github.com/lmflow-ai/lmflow/issues/530)).

- **Front-door overhaul:** update `README.md`, `README.zh-CN.md`, and `docs/web/index.md` with the real-time ONNX demo visual, an honest comparison table (LMFlow vs. MediaPipe / GStreamer / pure Python), and reproducible overhead/zero-copy/footprint benchmarks.
- **Curated contribution pool:** publish 8–10 self-contained plugin and Tier 2 `good first issue` / `help wanted` items (e.g., Whisper/VAD audio plugin, NCNN/MNN inference plugin, JSONL/NDJSON Source/Sink, RTSP input plugin, Windows FFmpeg packaging, OpenCL ops, Android real-time camera demo), each linked to `lmflow-plugin-template` and `lmflow-dev`.
- **Technical launch post:** publish an engineering deep dive covering the Rust scheduler + C ABI v6 design, Miri/TSan/first-principles concurrency hardening, and Python-to-native same-YAML deployment.

---

## Explicit Non-Goals

To stay fast, deterministic, and maintainable, LMFlow explicitly avoids:

- **Distributed / multi-process cluster orchestration** — LMFlow is a single-process, multi-threaded embedded dataflow engine (see [`docs/design.md`](docs/design.md)).
- **Bundling heavy ML runtimes into the core repository** — inference backends belong in out-of-tree plugins speaking Plugin ABI v3.
- **Breaking Core ABI v6 during `0.5.x`** — binary stability is a prerequisite for a healthy external plugin ecosystem.
- **Duplicating full flagship demos across every Tier 2 platform simultaneously** — Tier 1 leads with verified reference implementations; Tier 2 grows incrementally through community contributions.
