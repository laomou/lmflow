# lmflow

**English** | [简体中文](README.zh-CN.md)

[![crates.io](https://img.shields.io/crates/v/lmflow.svg?logo=rust)](https://crates.io/crates/lmflow)
[![PyPI](https://img.shields.io/pypi/v/pylmflow.svg?logo=pypi&logoColor=white)](https://pypi.org/project/pylmflow/)
[![docs](https://img.shields.io/badge/docs-lmflow-blue)](https://lmflow-ai.github.io/lmflow/)
[![ci](https://github.com/lmflow-ai/lmflow/actions/workflows/ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow/actions/workflows/ci.yml)
[![macos-ci](https://github.com/lmflow-ai/lmflow/actions/workflows/macos-ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow/actions/workflows/macos-ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

A **real-time multimodal and AI dataflow-graph engine** written in Rust behind a frozen **C ABI (Core ABI v6)** and versioned **Plugin ABI (v3)**. Prototype pipelines in Python, load out-of-tree C++/ONNX/FFmpeg plugins at runtime, and deploy the **exact same YAML graph** natively via the standalone CLI, C++, or Rust — with **zero Python runtime on the target device**.

📖 **Documentation**: <https://lmflow-ai.github.io/lmflow/> — [Rust](https://lmflow-ai.github.io/lmflow/rust/) · [C / C++](https://lmflow-ai.github.io/lmflow/cpp/) · [Python](https://lmflow-ai.github.io/lmflow/python/) · [Deep Dive](docs/launch-deep-dive.md) ([中文](docs/launch-deep-dive.zh-CN.md)) · [Design (中文)](https://lmflow-ai.github.io/lmflow/design/)

```mermaid
flowchart TB
  H["Hosts: lmflow CLI · Python (pylmflow) · Rust Crate · C / C++ SDK · Android / iOS / HarmonyOS"]
  E["Pure-Rust Engine (lmflow-core): Lock-Ordered Scheduler · Executors · Input Policies · Zero-Copy Arc Packets · Backpressure · --trace / --diag-dot"]
  K1["Rust Kernels\n(trait Kernel)"]
  K2["C++ Kernels\n(flow.hpp · 26 built-ins)"]
  K3["Python Kernels\n(@lmflow.kernel)"]
  K4["Out-of-Tree Plugins\n(ONNX · NCNN · Whisper · Llama · TTS)"]
  H -- "Core ABI v6 (lmflow/flow.h — frozen for 0.5.x–0.11.x)" --> E
  E -- "Plugin ABI v3 (lmflow/plugin.h)" --> K1 & K2 & K3 & K4
```

---

## Flagship Demo: Same-YAML Real-Time ONNX Vision Pipeline

[`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx) wraps ONNX Runtime as an out-of-tree **Plugin ABI v3** shared library (`OnnxInfer`, `OnnxDetect`, `OnnxDrawBoxes`, `OnnxJsonSink`, `OnnxSegment`, with configurable Execution Providers and `LMFlowGpuBuffer` zero-copy input) built against a prebuilt SDK tarball — no monorepo checkout required. Prototype custom nodes in Python via `lmflow.load_plugin()`, then run the **exact same YAML** natively in the CLI with zero Python overhead and built-in `--trace` / `--diag-dot` profiling:

```mermaid
flowchart LR
  SRC["ImageSequenceRead\n(built-in plugin)"] --> DET["OnnxDetect\n(ONNX Runtime plugin)"]
  DET --> ROUTE{"type: route\nconfidence >= threshold"}
  ROUTE -- "high confidence" --> DRAW["OnnxDrawBoxes"] --> WRITE["ImageSequenceWrite"]
  ROUTE -- "all / audit" --> JSON["OnnxJsonSink\n(on_error: skip tolerant)"]
```

**Reproducible 4-arm CI benchmark** (`tiny_vision_detector.onnx`, 30 frames @ 160×160, 2 corrupted frames skipped via `on_error: skip`, 0 YAML edits across tuning runs):

| Platform (GitHub Actions CI) | Configuration | Steady FPS | Stage p50 / p95 (ms) | Peak RSS (MiB) | Gain vs. Python Threaded |
|---|---|---:|---:|---:|---|
| **Linux x86_64** (`ubuntu-latest`) | `python_seq` | 876.7 | 0.94 / 1.00 | 57.9 | — |
| **Linux x86_64** (`ubuntu-latest`) | `python_threaded` | 709.4 | 1.13 / 5.57 | 60.4 | 1.00× |
| **Linux x86_64** (`ubuntu-latest`) | `lmflow_tuned` (CLI, 0 Python) | **2,333.3** | **0.16 / 0.32** | **39.6** | **3.29× FPS · 17.4× lower p95 · 34% less RSS** |
| **macOS arm64** (`macos-15`) | `python_seq` | 577.0 | 0.86 / 2.74 | 45.7 | — |
| **macOS arm64** (`macos-15`) | `python_threaded` | 642.9 | 1.80 / 14.74 | 48.4 | 1.00× |
| **macOS arm64** (`macos-15`) | `lmflow_tuned` (CLI, 0 Python) | **1,181.4** | **0.21 / 0.48** | **21.2** | **1.84× FPS · 30.7× lower p95 · 56% less RSS** |

Other official out-of-tree **Plugin ABI v3** repositories (prebuilt tarballs installable via `lmflow plugin install` with SHA-256 + ABI verification):
- **[`lmflow-ai/lmflow-llama`](https://github.com/lmflow-ai/lmflow-llama)** — Local LLM & VLM inference (`LlamaGenerate` wrapping `llama.cpp` GGUF + `mtmd` with `LMFlowGpuBuffer` zero-copy VLM input, cooperative low-TTFT token streaming, `Graph::reset()` weight reuse, `PromptTemplate`, CPU / Metal / Vulkan + Android `arm64-v8a` static build).
- **[`lmflow-ai/lmflow-tts`](https://github.com/lmflow-ai/lmflow-tts)** — Streaming neural TTS (`TtsSynthesize` wrapping `sherpa-onnx` Kokoro / Piper VITS / Matcha + offline synth fallback, cooperative `continue_streaming` PCM chunking, and live barge-in cancellation via `update_node_options`). Together with `lmflow-ncnn` + `lmflow-whisper` + `lmflow-llama`, it powers the flagship single-YAML **See + Hear + Think + Speak** full-duplex voice assistant ([guide](docs/demos/voice-assistant.md)).
- **[`lmflow-ai/lmflow-whisper`](https://github.com/lmflow-ai/lmflow-whisper)** — Streaming audio AI (`AudioVadGate` via Silero VAD / energy VAD + `WhisperTranscribe` via `whisper.cpp`, `type: route` speech branching, `on_error: skip`, and `--trace` RTF/RSS benchmarks).
- **[`lmflow-ai/lmflow-ncnn`](https://github.com/lmflow-ai/lmflow-ncnn)** — Lightweight edge & mobile inference (`NcnnInfer` wrapping Tencent NCNN with `LMFlowGpuBuffer` zero-copy input, `Graph::reset()` weight reuse, same-YAML Python ↔ CLI parity, dynamic desktop plugin, Android `arm64-v8a` static archive, and the 30 FPS YOLOv8n CameraX Android APK).
- **[`lmflow-ai/lmflow-plugin-template`](https://github.com/lmflow-ai/lmflow-plugin-template)** — 5-minute standalone C++17 plugin template repository.

In-repo domain plugins under [`plugins/`](plugins/) (built cleanly against an installed SDK): `lmflow-record` (deterministic multi-port capture, offline replay & golden diff), `lmflow-realtime-sinks` (non-blocking audio playback & preview sinks), `lmflow-rtsp` (RTSP ingest with live reconnect/options), `lmflow-jsonl`, and `lmflow-image`.

---

## Where LMFlow Fits

| Target Domain | What LMFlow Provides |
|---|---|
| **Real-time edge & on-device vision** | Camera / RTSP ingest, preprocessing, ONNX / NCNN detection, confidence routing (`type: route`), and cross-plugin `LMFlowGpuBuffer` zero-copy on desktop, Android, iOS, and HarmonyOS |
| **Streaming audio & multimodal voice AI** | Silero/energy VAD gating, `whisper.cpp` streaming ASR, cooperative token-streaming LLM/VLM (`llama.cpp`), streaming neural TTS (`sherpa-onnx`), and mid-stream barge-in in one YAML graph |
| **Python prototype → native production** | Mix `@lmflow.kernel` + NumPy/DLPack zero-copy with native C++ plugins during development, then run the **exact same YAML** on the **2.6 MB** native CLI or C++/Rust host |
| **Deterministic embedded execution** | Single-process multi-threaded Rust scheduler with bounded backpressure, `on_error: skip` fault isolation, zero-downtime live option updates, and `--contracts` / `--trace` / `--diag-dot` / deterministic replay |
| **Lightweight native packaging** | Standard Cargo, CMake `find_package(lmflow)`, prebuilt SDK tarballs, Android Prefab AAR, and Apple XCFramework built over a frozen Core ABI v6 & Plugin ABI v3 |

---

## Measured Overhead, Zero-Copy & Footprint

All native numbers below are reproducible directly from this repository using [`lmflow/benchmarks/lmflow_native_throughput`](lmflow/benchmarks/README.md) (**Linux x86_64, AMD Ryzen Threadripper PRO 5975WX, Release build**):

| Measurement (`Input → Rust Scheduler → C++ Kernel → Poller`) | Payload | Latency | Throughput / Result |
|---|---:|---:|---:|
| `c_api/pass_through/i64` (C ABI round-trip) | 8 B | **2.55 µs/pkt** | 391,421 pkt/s |
| `c_api/pass_through/buffer_768k` (O(1) `Arc` zero-copy) | 768 KiB | **2.46 µs/pkt** | 406,416 pkt/s (**~298 GiB/s effective**) |
| `c_api/callback_allocation_pool_off` (full write) | 75.5 MB F16 | 41.45 ms/frame | 1,737 MiB/s |
| `c_api/callback_allocation_pool_256m` (Graph buffer pool) | 75.5 MB F16 | **9.37 ms/frame** | **7,686 MiB/s (4.42× faster)** |
| Stripped native Linux x86_64 binaries | — | — | `lmflow` CLI **2.6 MB** · `liblmflow_core.so` **3.7 MB** |

> Notice that forwarding a **768 KiB** RGB frame takes the exact same **~2.5 µs** as an **8 B** integer — payloads cross the Rust/C++ ABI via reference counting, never by copying bytes.

---

## 3-Minute Quick Start

### 1. CLI & Introspection Loop (Zero-Source Discovery + Profiling)

Install the prebuilt CLI & C/C++ SDK in one command (SHA-256 verified against [GitHub Releases](https://github.com/lmflow-ai/lmflow/releases); see [docs/installation.md](docs/installation.md) for Homebrew, Android/Maven Central, and Apple SwiftPM):

```bash
# Homebrew (macOS arm64 & Linux x86_64 / aarch64)
brew install lmflow-ai/tap/lmflow
# Or SHA-256 verified installer (Linux / macOS):
curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh
# Windows (x64 PowerShell): irm https://lmflow-ai.github.io/lmflow/install.ps1 | iex
```

```bash
# 1. Install prebuilt official plugins (SHA-256 + Plugin ABI v3 verified)
lmflow plugin search
lmflow plugin install lmflow-onnx

# 2. Inspect every installed kernel and its machine-readable port contracts
lmflow kernels --json --contracts

# 3. Validate YAML, contracts, and task parameters offline (no worker threads started)
lmflow check-config graph.yaml --json -- input=numbers.txt output=doubled.txt factor=2

# 4. Run natively with live --ui inspector (or opt-in --ui-control for live option/route tuning) + Perfetto --trace + --diag-dot heatmap
lmflow run graph.yaml --ui 127.0.0.1:8080 --json --trace trace.json --diag-dot diag.dot -- \
  input=numbers.txt output=doubled.txt factor=2
```

### 2. Python (`pylmflow`)

```bash
pip install pylmflow                # prebuilt wheels (Linux x86_64/aarch64, macOS arm64, Windows x64)
```

```python
import lmflow

# Load any out-of-tree C++ Plugin ABI v3 shared library directly in Python:
# lmflow.load_plugin("build/liblmflow_onnx_plugin.so")

@lmflow.kernel("Double")
class Double(lmflow.Kernel):
    def process(self, cc):
        cc.emit(0, cc.input(0).as_int() * 2)

g = lmflow.Graph.from_yaml("""
nodes:
  - { name: d, kernel: Double, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
""")
out = g.add_poller("out")
g.start()
g.input("in").send(21, ts=0)
print(out.next(timeout=5.0).as_int())   # 42
g.close_all_inputs(); g.wait_done(timeout=5.0)
```

#### Prometheus metrics

`lmflow.metrics.PrometheusExporter` exposes existing graph, node, and input-queue statistics as Prometheus text on demand. It uses no background polling and adds no work to the scheduler hot path.

```python
from lmflow.metrics import PrometheusExporter

# Reuse the graph and poller constructed above.
with PrometheusExporter(g, graph_label="doubler").serve(port=9099):
    g.start()
    g.input("in").send(21, ts=0)
    print(out.next(timeout=5.0).as_int())   # 42
    g.close_all_inputs(); g.wait_done(timeout=5.0)
```

Scrape it from another terminal:

```bash
curl -fsS http://127.0.0.1:9099/metrics
```

The response includes graph run state, per-node packet/error/latency metrics, and per-input-queue depth/peak/backpressure metrics with `graph`, `node`, `kernel`, `port`, and `producer` labels. The `serve()` context manager stops and joins the HTTP thread automatically; when using `start_http_server()` directly, call `server.stop()` during shutdown.

The server binds to loopback by default. A non-loopback bind exposes graph, node, kernel, producer, and counter data over unauthenticated, unencrypted HTTP; use that mode only on a trusted network, restrict access with a firewall, or put the endpoint behind an authenticated TLS reverse proxy.

`serve()` and `start_http_server()` accept `shutdown_timeout` (default: 5 seconds). Shutdown stops accepting scrapes and waits for in-flight requests to finish. If the timeout expires, `stop()` raises `TimeoutError`; keep the graph alive and call `stop()` again to continue waiting before closing the graph.

<details>
<summary>Python details: optional FFmpeg 7.x plugins, asyncio typed events, KernelRunner &amp; building from source</summary>

- **FFmpeg media plugins (Linux/macOS wheels):** wheels include all 11 FFmpeg audio/video C++ kernels (`AudioCapture`, `AudioFileRead`, `AudioFileWrite`, `AudioDecode`, `AudioEncode`, `VideoCapture`, `VideoFileRead`, `VideoFileWrite`, `VideoDecode`, `VideoEncode`, `MediaMux`) as optional plugins that load compatible host **FFmpeg 7.x** shared libraries at import time (the wheel redistributes no FFmpeg binaries). If FFmpeg is absent, import still succeeds; inspect availability via `lmflow.has_ffmpeg_kernels()` / `lmflow.ffmpeg_kernel_load_error()`, or configure `LMFLOW_FFMPEG_LIBRARY_DIR` / `LMFLOW_DISABLE_FFMPEG_KERNELS=1`. See [`lmflow/examples/ffmpeg/`](lmflow/examples/ffmpeg/README.md).
- **Asyncio typed output events** (see [`lmflow/examples/python/async_pipeline`](lmflow/examples/python/async_pipeline)):
  ```python
  async for event in graph.events("out"):
      if isinstance(event, lmflow.PacketEvent):
          handle(event.packet)
      elif isinstance(event, lmflow.TimestampBoundEvent):
          advance_watermark(event.timestamp)
      else:  # DoneEvent
          break
  ```
- **Unit-testing a single kernel without YAML or executors** (`KernelRunner` in Rust, C++, and Python):
  ```python
  runner = lmflow.KernelRunner("Double", input_ports=1, output_ports=1)
  runner.initialize(); runner.begin_run()
  runner.add_input(0, 21, ts=7); runner.process(7)
  assert runner.try_next(0).as_int() == 42
  runner.end_run(); runner.shutdown()
  ```
- **DLPack zero-copy interop & live control plane:** `Packet` / `from_dlpack()` / `from_dlpack_gpu()` implement DLPack v0.8 & v1.0 (`__dlpack__` / `__dlpack_device__`) for zero-copy tensor exchange with PyTorch, JAX, and CuPy without extra build dependencies; `Graph.update_node_options()` / `node_options_json()` update node options and `route` rules live without restarting the graph.
- **Type stubs & event-loop hosts:** full pybind11 declarations live in `lmflow/python/lmflow/__init__.pyi`; `DelegatingExecutor` hosts can bound work per tick via `Graph.pump_steps(max_steps)`.
- **Building wheels from source** (only prebuilt wheels are published to PyPI):
  ```bash
  git clone --recursive https://github.com/lmflow-ai/lmflow
  pip install ./lmflow          # scikit-build-core drives root CMake → cargo + pybind11
  ```

</details>

### 3. Rust (Pure Engine Crate — Zero C++ Toolchain)

```bash
cargo add lmflow
```

```rust
use lmflow::{register_kernel, Graph, Kernel, KernelCtx, Packet};

#[derive(Default)]
struct Double;
impl Kernel for Double {
    fn process(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
        let v = cc.input(0).and_then(|p| p.as_i64()).unwrap_or(0);
        cc.emit(0, Packet::from_i64(v * 2))
    }
}

register_kernel::<Double>("Double")?;          // register before building the graph
let g = Graph::from_yaml(yaml)?;
```

Working in this repo instead:

```bash
cd lmflow/core && cargo test                   # pure-Rust engine, ABI layout & kernel tests
cd ../.. && cmake -B build && cmake --build build && ctest --test-dir build
```

### 4. C++ Kernel & Out-of-Tree Plugin (Prebuilt SDK + CMake)

Consume any released `lmflow-v0.10.0-<platform>.tar.gz` archive with standard CMake:

```cmake
find_package(lmflow REQUIRED)
lmflow_add_plugin(my_plugin SOURCES my_kernel.cc)        # runtime Plugin ABI v3 library
# target_link_libraries(my_app PRIVATE lmflow::kernels)  # or embed static bundled kernels
```

```cpp
#include "lmflow/plugin.hpp"

class PassThroughKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) { c.InputSetAny(0); c.OutputSetAny(0); }
  lmflow::Status Process(lmflow::Context& cc) override {
    cc.Forward(0, 0);                      // O(1) zero-copy passthrough
    return lmflow::Status::Ok();
  }
};
```

---

## Core Concepts

| Concept | Description |
|---|---|
| `Graph` | A computation graph declared in YAML; handles init, start, input-close, reset, and termination |
| `Node` | A node in the graph holding one kernel instance (plus `type: route` / `type: block` control nodes) |
| `Kernel` | Compute logic implementing `Initialize / BeginRun / Process / EndRun / Shutdown` + `GetContract` |
| `Edge / Port` | Named connections carrying bounded queues of timestamped packets with configurable input policies (`sync`, `immediate`, `fixed_size`, `sync_set`, `batch`) and `back_edges` |
| `Packet` | An immutable `Arc`-shared payload + microsecond timestamp; zero-copy clone/forward + CoW |
| `Contract` | Port type contract checked statically across concrete edges at build time and probed via `lmflow kernels --contracts` |
| `Poller / Observer` | Pull or push graph output; bounded Pollers support `block` / `drop` / `latest` policies |

Concrete port contracts are checked across edges at graph-build time (so `I64 → F64` fails before execution starts), `any` endpoints preserve runtime packet checks, and every kernel's emitted packets are validated against its declared output contract.

---

## Command-Line Interface

The standalone `lmflow` binary (in `lmflow/cli`) validates graphs, executes self-contained pipelines, profiles performance, and introspects installed plugins:

```bash
lmflow plugin search|install|list|verify|remove ...
lmflow check-config graph.yaml [--json|--dot] [-- <key=value>...]
lmflow run graph.yaml [--ui [addr]] [--ui-control [addr]] [--json] [--trace <file.json>] [--diag-dot <file.dot>] [-- <key=value>...]
lmflow kernels [--json] [--contracts]
lmflow --help | --version
```

- **`check-config`**: parses YAML, expands `include` and `subgraphs`, substitutes `${key}` task parameters, and validates topology, ports, queue policies, and executor references without starting worker threads.
- **`run`**: executes the graph to completion, emits machine-readable stats under `--json` (stdout only; engine/kernel logs go to stderr), and optionally serves the read-only live Web Inspector (`--ui`) or opt-in loopback live option/route control panel (`--ui-control`, see [`docs/runtime-control-plane.md`](docs/runtime-control-plane.md)), plus Chrome Trace / Perfetto timelines (`--trace`) and latency/backpressure-annotated Graphviz topologies (`--diag-dot`).
- **`kernels --json --contracts`**: invokes each loaded kernel's `GetContract` in read-only probing mode and emits deterministic JSON with implementation language, port names/tags, payload types, and `required_side_packets`.
- **Task parameters (`-- key=value`)**: whole-value `${key}` preserves parsed scalar type (`factor=2` → integer); embedded placeholders insert raw text (`output-${name}.txt`). Missing, duplicate, invalid, or unused parameters fail loudly.
- **Built-in CLI kernels**: `FileSource` / `FileSink` (Rust `i64` line adapters) are built into `lmflow`; all 26 bundled base/image C++ kernels (including `ImageSequenceRead`, `ImageSequenceWrite`, `ImageToAscii`) load from `kernels/` beside the executable or `LMFLOW_KERNEL_PATH`. See [`lmflow/examples/cli`](lmflow/examples/cli) and the YAML editor schema [`docs/lmflow-config.schema.json`](docs/lmflow-config.schema.json).

---

## Native SDK, CMake Switches & Mobile

Each tagged [GitHub Release](https://github.com/lmflow-ai/lmflow/releases) ships per-platform archives (`linux-x86_64`, `linux-aarch64`, `macos-arm64`, `windows-x86_64`, `ios-arm64`, `android-arm64`, plus `-ffmpeg` desktop variants, Android Prefab AAR, and Apple `CLmFlow.xcframework`):

```text
lmflow-v0.10.0-linux-x86_64/
├── bin/lmflow          executable CLI (desktop archives)
├── bin/kernels/        liblmflow_cpp_plugin + optional FFmpeg media plugins
├── FFMPEG-ABI.txt      exact native FFmpeg runtime ABI majors (FFmpeg variants)
├── include/lmflow/     flow.h · flow.hpp · plugin.h · plugin.hpp · mat.hpp · gpu_buffer.h · gpu_buffer.hpp · flow_platform_log.hpp
└── lib/                liblmflow_core.{a,so} · liblmflow_kernels.a · liblmflow.so · cmake/lmflow/
```

<details>
<summary>Local CMake build switches, FFmpeg runtime ABI notes, exported targets &amp; mobile examples</summary>

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DLMFLOW_BUILD_SHARED_LIBS=ON \
  -DLMFLOW_BUILD_CLI=ON
cmake --build build
ctest --test-dir build
cmake --install build --prefix /opt/lmflow
```

- `LMFLOW_BUILD_SHARED_LIBS=ON` (default): installs `liblmflow_core.so` and core-only `liblmflow.so`. Set `OFF` for static `liblmflow_core.a` + `liblmflow_kernels.a`.
- `LMFLOW_BUILD_CLI=ON`: builds `bin/lmflow` + `bin/kernels/liblmflow_cpp_plugin`.
- `LMFLOW_BUILD_PYTHON=ON`: builds the Python extension (requires `LMFLOW_BUILD_SHARED_LIBS=ON`).
- `LMFLOW_BUILD_FFMPEG_PLUGINS=ON` (default `OFF`): builds all 11 audio/video kernels as runtime plugins (CLI requires FFmpeg 5.1+ dev libs at build time and matching ABI majors listed in `FFMPEG-ABI.txt` at runtime; Python compiles against FFmpeg 7.x headers and loads host FFmpeg 7.x at runtime).
- Exported CMake targets: `lmflow::kernels` (core + static bundled kernels), `lmflow::lmflow` (core only), `lmflow::core` / `lmflow::core_static`, `lmflow::plugin` + `lmflow_add_plugin()` (out-of-tree Plugin ABI v3 helper), `lmflow::cli`, and opt-in `lmflow::opencv`.
- First-class mobile SDK packages: **Android Prefab AAR + Kotlin SDK** ([`lmflow/android`](lmflow/android), 1-line Gradle dependency, STL-agnostic `lmflow-android::lmflow` Prefab target, 16 KB page-aligned) and **Apple `CLmFlow.xcframework` + SwiftPM** ([`lmflow-ai/lmflow-apple`](https://github.com/lmflow-ai/lmflow-apple) / [`lmflow/apple`](lmflow/apple), `ios-arm64` + `ios-arm64-simulator` + `macos-arm64`, `import LmFlow`).
- Real-time mobile camera & minimal static-link examples (`lmflow::InstallPlatformLogSink()`): [`lmflow/examples/android/camerax_vision`](lmflow/examples/android/camerax_vision) (Android CameraX zero-copy vision app), [`lmflow/examples/ios/avfoundation_vision`](lmflow/examples/ios/avfoundation_vision) (iOS AVFoundation + CoreVideo zero-copy + SwiftUI live-control vision app), [`lmflow/examples/harmonyos/camerax_vision`](lmflow/examples/harmonyos/camerax_vision) (HarmonyOS CameraKit zero-copy vision app, NAPI + native SDK), [`lmflow/examples/android/hello_world`](lmflow/examples/android/hello_world) (minimal JNI), [`lmflow/examples/ios/hello_world`](lmflow/examples/ios/hello_world) (minimal Swift), [`lmflow/examples/harmonyos/hello_world`](lmflow/examples/harmonyos/hello_world) (minimal NAPI).

</details>

---

## Repository Layout & Benchmarks

<details>
<summary>Repository layout</summary>

```text
lmflow/
├── lmflow/                    All first-party source
│   ├── core/                  Pure-Rust engine crate (`lmflow`, Core ABI v6)
│   ├── cli/                   Standalone CLI crate (`lmflow-cli`, --contracts / --trace / --diag-dot)
│   ├── include/lmflow/        Public headers — flow.h · flow.hpp · plugin.h · plugin.hpp · mat.hpp · gpu_buffer.{h,hpp} · flow_platform_log.hpp
│   ├── adapters/              Optional adapters — opencv/ · opencl/ · vulkan/
│   ├── android/               Android Prefab AAR + Kotlin SDK (16 KB aligned, stl: none)
│   ├── apple/                 Apple CLmFlow.xcframework + SwiftPM package (`import LmFlow`)
│   ├── cpp/                   26 bundled C++ kernels · ABI checks · tests
│   ├── python/                pybind11 extension + `lmflow` package + DLPack + .pyi stubs
│   ├── benchmarks/            Native C ABI, Python/NumPy, and repeatable benchmark runners
│   └── examples/              cli/ · cpp/ · rust/ · python/ · ffmpeg/ · rtsp/ · voice_assistant/ · android/ · ios/ · harmonyos/
├── plugins/                   In-repo SDK plugins — lmflow-record · lmflow-realtime-sinks · lmflow-rtsp · lmflow-jsonl · lmflow-image
├── .agents/skills/            Agent skills: `lmflow` (YAML/CLI/profiling) & `lmflow-dev` (kernel/plugin authoring)
├── cmake/                     engine.cmake · install-sdk.cmake · lmflowConfig.cmake.in
├── docs/                      design.md · installation.md · runtime-control-plane.md · gpu-buffer-contract.md · benchmarks/ · demos/ · web/
├── ROADMAP.md                 Milestones & non-goals
├── CHANGELOG.md               Unified release notes across crate, wheel, and native SDK
├── CMakeLists.txt             Single top-level native + Python build definition
└── pyproject.toml             Python wheel (scikit-build-core → root CMake)
```

</details>

Reproduce benchmarks across Rust, native C ABI, and Python/NumPy (see [`lmflow/benchmarks/README.md`](lmflow/benchmarks/README.md)):

```bash
cd lmflow/core
cargo bench --bench dispatch    # scheduler/executor dispatch
cargo bench --bench throughput  # Rust Input → Graph → Poller
cargo bench --bench packet      # Packet clone and copy-on-write
```

---

## Documentation & Agent Skills

- **Portal:** <https://lmflow-ai.github.io/lmflow/> — [Install](https://lmflow-ai.github.io/lmflow/install/) · [Rust API](https://lmflow-ai.github.io/lmflow/rust/) ([docs.rs](https://docs.rs/lmflow)) · [C / C++ Guide](https://lmflow-ai.github.io/lmflow/cpp/) · [Plugins](https://lmflow-ai.github.io/lmflow/plugins/) · [Python API](https://lmflow-ai.github.io/lmflow/python/) · [Control Plane](https://lmflow-ai.github.io/lmflow/control-plane/) · [GPU Zero-Copy](https://lmflow-ai.github.io/lmflow/gpu/) · [Voice Assistant](https://lmflow-ai.github.io/lmflow/voice-assistant/) · [Qualification](https://lmflow-ai.github.io/lmflow/qualification/) · [Deep Dive](https://lmflow-ai.github.io/lmflow/deep-dive/) · [Design (中文)](https://lmflow-ai.github.io/lmflow/design/)
- **Key Docs:** [`docs/installation.md`](docs/installation.md) · [`docs/launch-deep-dive.md`](docs/launch-deep-dive.md) ([中文](docs/launch-deep-dive.zh-CN.md)) · [`docs/runtime-control-plane.md`](docs/runtime-control-plane.md) · [`docs/gpu-buffer-contract.md`](docs/gpu-buffer-contract.md) · [`docs/benchmarks/gpu-zero-copy.md`](docs/benchmarks/gpu-zero-copy.md) · [`docs/demos/voice-assistant.md`](docs/demos/voice-assistant.md) · [`docs/kernel-plugins.md`](docs/kernel-plugins.md) · [`docs/conditional-routing.md`](docs/conditional-routing.md) · [`docs/qualification-report.md`](docs/qualification-report.md) · [`docs/production-readiness.md`](docs/production-readiness.md) · [`docs/support-tiers.md`](docs/support-tiers.md) · [`ROADMAP.md`](ROADMAP.md) · [`CHANGELOG.md`](CHANGELOG.md)
- **Built-in Agent Skills:** [`lmflow`](.agents/skills/lmflow/SKILL.md) (YAML authoring, contract discovery & `--trace`/`--diag-dot` profiling) and [`lmflow-dev`](.agents/skills/lmflow-dev/SKILL.md) (Rust/C++/Python kernel & Plugin ABI v3 authoring).

Local site preview (`.github/workflows/docs.yml` deploys on every push to `main`):

```bash
pip install pdoc                                    # brings markdown2 + pygments
cargo doc --no-deps --manifest-path lmflow/core/Cargo.toml
python docs/web/build.py site
cp -R lmflow/core/target/doc/. site/rust/ && rm -f site/rust/.lock
python -m pdoc lmflow -o site/python                # requires `pip install .` first
python -m http.server -d site 8000
```

## Contributing

Contributions are welcome — especially **out-of-tree Plugin ABI v3 plugins** (start from [`lmflow-ai/lmflow-plugin-template`](https://github.com/lmflow-ai/lmflow-plugin-template)) and **Tier 2 platform/backend improvements** (Windows FFmpeg packaging, OpenCL ops, Android/iOS/HarmonyOS real-device demos).

- Browse open starter tasks: [`good first issue`](https://github.com/lmflow-ai/lmflow/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) · [`help wanted`](https://github.com/lmflow-ai/lmflow/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)
- Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for local build/test commands & ABI guardrails, and [`docs/support-tiers.md`](docs/support-tiers.md) for Tier 1 / Tier 2 boundaries.
