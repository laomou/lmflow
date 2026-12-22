# Why We Built a Bazel-Free Multimodal Dataflow Engine in Rust Behind a Stable C ABI

Real-time media and AI inference pipelines have an awkward tooling gap.

If you stay in pure Python, you can assemble a prototype in an afternoon — until camera decoding, image preprocessing, ONNX/TensorRT inference, and visualization collide with the GIL, unpredictable tail latencies, and redundant memory copies. If you move to **MediaPipe**, you get a battle-tested graph execution model, but your team inherits Bazel, Protobuf schemas, and a heavyweight C++ monorepo build that is painful to embed inside a Rust service, a plain CMake app, or a slim edge device. If you reach for **GStreamer**, you get unmatched media transport plumbing, yet typed AI contracts, cross-language Python/Rust/C++ kernels, and declarative latency/backpressure profiling feel bolted on rather than native.

**LMFlow** is our answer to that gap: a single-process, multi-threaded **dataflow-graph compute engine** written in pure Rust, exposed behind a single frozen **C ABI (Core ABI v6)** and a versioned **Plugin ABI (v3)**, with **zero Bazel and zero Protobuf**.

The goal is simple: **prototype a multimodal pipeline in Python, then deploy the exact same YAML graph natively via the `lmflow` CLI, C++, or Rust — with zero Python runtime on the target device.**

---

## 1. Architecture: One Pure-Rust Core, Any-Language Kernels

Every LMFlow graph is a directed dataflow graph declared in YAML. Nodes hold **kernels**; edges carry queues of immutable, reference-counted, **timestamped packets**.

```text
  Host (CLI / Python / Rust / C++ / Mobile)
        │  Core ABI v6  (lmflow/flow.h — frozen for 0.5.x)
        ▼
  Pure-Rust Engine (lmflow-core)
  · Lock-ordered scheduler · ThreadPool & Delegating executors
  · Sync / Immediate / FixedSize / SyncSet / Batch input policies
  · Bounded backpressure · Graph buffer pool · Watchdog · Trace & DOT
        │  Plugin ABI v3  (lmflow/plugin.h — additive-only)
        ▼
  Kernels (Rust trait · C++ flow.hpp · Python @lmflow.kernel · Out-of-tree .so/.dylib/.dll)
```

Three architectural choices define how the engine behaves in production:

### A. Language-Agnostic Execution Through One Vtable
A kernel never knows what language its upstream producer or downstream consumer is written in. Rust `trait Kernel`, C++ `lmflow::Kernel`, Python `@lmflow.kernel`, and dynamically loaded shared-library plugins all register through the same function-pointer vtable (`Initialize`, `BeginRun`, `Process`, `EndRun`, `Shutdown`, `GetContract`). You can mix a C++ FFmpeg decoder, a C++ ONNX Runtime detector, and a Python prototyping sink inside the same graph — and later swap the Python sink for a C++ plugin without touching the graph topology.

### B. Thin Core + Out-of-Tree Heavy Runtimes
We deliberately keep heavy ML and media runtimes **out of the core crate and out of the main repository**.
- The published `lmflow` Rust crate compiles with `cargo build` and **zero C++ toolchain**.
- On Linux x86_64 (Release, stripped), `liblmflow_core.so` is **3.7 MB** and the standalone `lmflow` CLI binary is **2.6 MB**.
- Bundled base/image C++ kernels and optional FFmpeg media kernels ship as runtime plugins next to the executable; heavy inference engines like ONNX Runtime live in standalone repositories (e.g. [`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx)) built against the prebuilt SDK tarball via CMake's `find_package(lmflow REQUIRED)` and `lmflow_add_plugin()`.

### C. Reject Unsupported Configuration Loudly
Silent fallback is the hardest failure mode to debug in streaming systems. LMFlow checks port contracts statically at graph-build time (connecting an `I64` output to an `F64` input fails before any thread spawns) and returns `LMFLOW_ERR_UNSUPPORTED` whenever a config requests an unimplemented feature. Every kernel's emitted packets are also checked against its declared output contract at runtime.

---

## 2. Hardening the Concurrency & FFI Boundary from First Principles

Putting a multi-threaded Rust scheduler underneath C++ and Python callbacks means every subtle race or lifetime bug becomes an instant crash or deadlock. Rather than relying on ad-hoc stress testing, LMFlow treats concurrency and FFI safety as structural invariants enforced continuously in CI (**ThreadSanitizer** as a required gate, plus **AddressSanitizer** and **Miri**):

1. **Never hold engine locks across user callbacks.** All scheduler state transitions, watermark checks, and queue pushes happen under a strict, documented lock order, and every lock is released before invoking `Initialize`, `Process`, `EndRun`, `Shutdown`, or packet payload destructors. A slow or re-entrant callback cannot wedge the scheduler.
2. **Panic-safe FFI firewall.** Every `extern "C"` entrypoint wraps execution in `catch_unwind`, converts panics into `LMFLOW_ERR_PANIC`, and records diagnostics in thread-local/graph-local error storage — never unwinding across C or Python frames.
3. **Deterministic callback-lifetime & drop-order discipline.** Input packets are validated for timestamp monotonicity and type-ID validity before entering watermark wait or ingress guards; custom payload destructors run outside internal locks; Python callbacks track interpreter lifetime cleanly across repeated embedded runs.
4. **Zero-copy `Packet` forwarding with copy-on-write.** A `Packet` is an `Arc`-backed immutable payload plus a microsecond timestamp. Calling `cc.forward(in_port, out_port)` increments a reference count without touching the underlying buffer, and kernels needing mutable frame buffers can draw from a Graph-scoped buffer pool via `lmflow_packet_new_buffer_uninit`.

---

## 3. Measured Numbers: Scheduling Overhead, Zero-Copy, and Buffer Pooling

Numbers beat adjectives. All microbenchmarks below are reproducible directly from this repository using [`lmflow/benchmarks/lmflow_native_throughput`](../lmflow/benchmarks/README.md) on **Linux x86_64 (AMD Ryzen Threadripper PRO 5975WX, Release build, 10,000 iterations)**:

```bash
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release \
  -DLMFLOW_BUILD_TESTS=OFF -DLMFLOW_BUILD_BENCHMARKS=ON
cmake --build build-bench --target lmflow_native_throughput --parallel
./build-bench/lmflow/benchmarks/lmflow_native_throughput 10000 --json
```

| Benchmark (`Input → Rust Scheduler → C++ Kernel → Poller`) | Payload | Latency / Packet | Throughput | Effective Bandwidth |
|---|---:|---:|---:|---:|
| `c_api/pass_through/i64` | 8 B | **2.55 µs** | 391,421 pkt/s | 3.0 MiB/s |
| `c_api/pass_through/buffer_768k` | 768 KiB | **2.46 µs** | 406,416 pkt/s | **304,812 MiB/s (~298 GiB/s)** |
| `c_api/callback_allocation_pool_off` (full write) | 75.5 MB F16 | 41.45 ms | 24.1 frame/s | 1,737 MiB/s |
| `c_api/callback_allocation_pool_256m` (pool reuse) | 75.5 MB F16 | **9.37 ms** | **106.7 frame/s** | **7,686 MiB/s (4.42×)** |

Two takeaways stand out:

- **True O(1) zero-copy forwarding across the C ABI:** forwarding a 768 KiB RGB frame takes the exact same **~2.5 µs** as forwarding an 8-byte integer — proof that payload bytes never move across the Rust/C++ boundary.
- **4.42× faster large-frame allocation with Graph buffer pooling:** for 75.5 MB (3072×4096×3 F16) frames where every iteration overwrites the full image, enabling a 256 MiB Graph buffer pool eliminates OS page-fault and zero-fill churn, cutting per-frame cost from **41.45 ms** down to **9.37 ms**.

---

## 4. Same-YAML Deployment: Python Prototype to Zero-Python ONNX Pipeline

Microbenchmarks only measure the engine floor. To prove the full developer workflow end-to-end, we built [`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx) — a standalone out-of-tree ONNX Runtime plugin (`OnnxDetect`, `OnnxDrawBoxes`, `OnnxJsonSink`) running a real-time vision graph with **confidence-based conditional routing (`type: route`)**:

```text
ImageSequenceRead ──► OnnxDetect ──► route (confidence >= threshold)
                                        ├──► OnnxDrawBoxes ──► ImageSequenceWrite
                                        └──► OnnxJsonSink  (metadata / audit trail)
```

During exploration, a developer loads the native plugin directly into Python and wires quick Python post-processing kernels using `@lmflow.kernel`:

```python
import lmflow

lmflow.load_plugin("build/liblmflow_onnx_plugin.so")   # registers OnnxDetect / OnnxDrawBoxes / OnnxJsonSink
# Prototype custom logic in Python against the exact same YAML graph...
```

When ready to deploy to an edge device or headless server, **nothing in `pipeline.yaml` changes** — just invoke the standalone `lmflow` CLI with task parameters after `--`:

```bash
LMFLOW_KERNEL_PATH=./build \
  lmflow run graphs/pipeline.yaml --json --trace trace.json --diag-dot diag.dot -- \
    frames_dir=./frames model=./model.onnx threads=2 max_in_flight=2 queue_size=16
```

### Reproducible 4-Arm Benchmark (`lmflow-ai/lmflow-onnx` CI)

Running the exact same `tiny_vision_detector.onnx` workload (30 frames @ 160×160, including 2 corrupted/skipped frames handled via `on_error: skip`) across four configurations on GitHub Actions runners:

| Platform | Configuration | Steady FPS | Stage p50 / p95 (ms) | Peak RSS (MiB) | Speedup vs. Python Threaded |
|---|---|---:|---:|---:|---:|
| **Linux x86_64** (`ubuntu-latest`) | `python_seq` | 876.7 | 0.94 / 1.00 | 57.9 | — |
| **Linux x86_64** (`ubuntu-latest`) | `python_threaded` | 709.4 | 1.13 / 5.57 | 60.4 | 1.00× |
| **Linux x86_64** (`ubuntu-latest`) | `lmflow_tuned` (CLI, 0 Python) | **2,333.3** | **0.16 / 0.32** | **39.6** | **3.29× FPS · 17.4× lower p95 · 1.53× less RSS** |
| **macOS arm64** (`macos-15`) | `python_seq` | 577.0 | 0.86 / 2.74 | 45.7 | — |
| **macOS arm64** (`macos-15`) | `python_threaded` | 642.9 | 1.80 / 14.74 | 48.4 | 1.00× |
| **macOS arm64** (`macos-15`) | `lmflow_tuned` (CLI, 0 Python) | **1,181.4** | **0.21 / 0.48** | **21.2** | **1.84× FPS · 30.7× lower p95 · 2.28× less RSS** |

Notice what happened when naive Python threading was added (`python_threaded`): on Linux, GIL contention actually made threaded Python **slower** than sequential Python (709 vs 877 FPS) and blew p95 latency from 1.00 ms to 5.57 ms; on macOS, p95 jumped to **14.74 ms**. In LMFlow's native CLI mode, the exact same graph sustains **0.32–0.48 ms p95**, uses **35–56% less memory**, and requires zero YAML edits to tune thread count, in-flight concurrency, and queue bounds.

---

## 5. Built-In Introspection for Humans and Coding Agents

Historically, tuning a streaming graph meant reading C++ kernel source code to guess port names, adding ad-hoc `std::chrono` timers, and manually hunting down which queue triggered backpressure.

In `v0.5.1`, LMFlow turns that into a single closed-loop CLI workflow — equally ergonomic for engineers and AI coding agents:

1. **Discover every installed plugin's port contracts without reading C++:**
   ```bash
   LMFLOW_KERNEL_PATH=./build lmflow kernels --json --contracts
   ```
   A read-only probing mode invokes each kernel's `GetContract` callback (Core ABI v6, zero ABI break) and emits exact input/output port tags, payload types, and `required_side_packets`.
2. **Validate topology, contracts, and task parameters offline:**
   ```bash
   lmflow check-config pipeline.yaml --json -- threads=2
   ```
3. **Profile execution and pinpoint bottlenecks in one run:**
   ```bash
   lmflow run pipeline.yaml --json --trace trace.json --diag-dot diag.dot
   ```
   `trace.json` opens directly in [Perfetto](https://ui.perfetto.dev/) or `chrome://tracing`; `diag.dot` exports a Graphviz topology heatmap annotated with per-node average/max process time, error/skip counts, and per-edge backpressure block counts and wait durations.
4. **First-class Agent Skills:** the repository ships [`lmflow`](../.agents/skills/lmflow/SKILL.md) (for authoring, validating, and profiling YAML graphs) and [`lmflow-dev`](../.agents/skills/lmflow-dev/SKILL.md) (for writing and testing Rust, C++, and Python kernels against Core ABI v6 / Plugin ABI v3).

---

## 6. Explicit Non-Goals & Building Your First Plugin in 5 Minutes

LMFlow intentionally stays focused:
- **Not a distributed cluster scheduler** — LMFlow is a single-process embedded engine; use Ray/Dask/Kafka for cross-machine orchestration.
- **Not a kitchen-sink ML monorepo** — Core ABI v6 and Plugin ABI v3 are frozen (additive-only) across `0.5.x` so external plugins build cleanly against prebuilt SDK tarballs.
- **Honest platform tiers** — Linux x86_64/aarch64 and macOS arm64 are Tier 1; Windows MSVC, OpenCL, and Android/iOS/HarmonyOS stay CI-green as Tier 2 with clear `help wanted` milestones (see [`docs/support-tiers.md`](support-tiers.md)).

Want to wrap your own inference runtime, sensor driver, or media filter? Start from the standalone template repository — no monorepo clone required:

- **5-minute plugin template:** [`lmflow-ai/lmflow-plugin-template`](https://github.com/lmflow-ai/lmflow-plugin-template)
- **Flagship ONNX vision pipeline & benchmark:** [`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx)
- **Documentation & API reference:** <https://lmflow-ai.github.io/lmflow/>
- **Roadmap & open contribution issues:** [`ROADMAP.md`](../ROADMAP.md) · [Good First Issues](https://github.com/lmflow-ai/lmflow/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
