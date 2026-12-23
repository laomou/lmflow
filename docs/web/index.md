<section class="hero">
  <div class="hero-eyebrow">v0.9.0 &middot; Core ABI v6 &middot; Plugin ABI v3 &middot; Zero Bazel</div>
  <h1>Real-time multimodal &amp; AI dataflow graphs, <span class="accent-text">built in Rust.</span></h1>
  <p class="hero-lead">
    <strong>lmflow</strong> is a single-process, multi-threaded dataflow-graph compute engine behind a frozen
    <strong>C ABI</strong>. Prototype pipelines in Python, load out-of-tree C++/ONNX/FFmpeg plugins via
    Plugin ABI v3, and deploy the <strong>exact same YAML</strong> natively via the standalone CLI, C++, or Rust.
  </p>
  <div class="hero-actions">
    <a class="btn btn-primary" href="#quick-start">Quick Start</a>
    <a class="btn btn-secondary" href="https://github.com/lmflow-ai/lmflow-onnx">ONNX Vision Demo</a>
    <a class="btn btn-secondary" href="deep-dive/">Engineering Deep Dive</a>
    <a class="btn btn-secondary" href="https://github.com/lmflow-ai/lmflow-plugin-template">5-Min Plugin Template</a>
  </div>
</section>

<section class="metrics-strip" aria-label="Key measured characteristics">
  <div class="metric-card">
    <div class="metric-value teal">2.46 &micro;s</div>
    <div class="metric-label">768 KiB Zero-Copy Forward</div>
    <div class="metric-note">O(1) Arc refcount across C ABI (~298 GiB/s effective; 8 B i64 is 2.55 &micro;s)</div>
  </div>
  <div class="metric-card">
    <div class="metric-value accent">3.29&times; FPS</div>
    <div class="metric-label">vs. Threaded Python (ONNX)</div>
    <div class="metric-note">2,333 FPS &middot; 0.32 ms p95 &middot; 34&ndash;56% lower peak RSS on same YAML</div>
  </div>
  <div class="metric-card">
    <div class="metric-value">2.6 MB</div>
    <div class="metric-label">Stripped Native CLI</div>
    <div class="metric-note">liblmflow_core.so 3.7 MB &middot; heavy runtimes stay out-of-tree</div>
  </div>
  <div class="metric-card">
    <div class="metric-value">ABI v6 / v3</div>
    <div class="metric-label">Frozen Across 0.5.x–0.11.x</div>
    <div class="metric-note">Additive-only binary contract &middot; TSan-gated concurrency</div>
  </div>
</section>

## Architecture

Nodes hold **kernels**; edges carry queues of immutable, reference-counted, **timestamped packets**. Because every host and kernel crosses the same C ABI vtable, a kernel never knows what language its upstream or downstream neighbor is written in.

<div class="diagram-frame">
  <svg viewBox="0 0 820 265" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="LMFlow architecture diagram: Hosts call Core ABI v6 into the Pure-Rust Engine, which invokes Rust, C++, Python, and out-of-tree plugins via Plugin ABI v3.">
    <defs>
      <marker id="arrow-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--accent-2)"/>
      </marker>
      <marker id="arrow-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--accent)"/>
      </marker>
    </defs>

    <!-- Hosts Layer -->
    <rect x="20" y="14" width="780" height="54" rx="10" fill="var(--bg-subtle)" stroke="var(--border-strong)" stroke-width="1.3"/>
    <text x="38" y="36" fill="var(--fg-soft)" font-size="11" font-weight="700" font-family="ui-monospace, monospace">HOSTS</text>
    <text x="38" y="55" fill="var(--fg)" font-size="13.5" font-weight="600" font-family="system-ui, sans-serif">lmflow CLI  &middot;  Python (pylmflow)  &middot;  Rust Crate  &middot;  C / C++ SDK  &middot;  Android / iOS / HarmonyOS</text>

    <!-- Arrow 1 -->
    <line x1="410" y1="68" x2="410" y2="96" stroke="var(--accent-2)" stroke-width="2" marker-end="url(#arrow-teal)"/>
    <rect x="424" y="72" width="232" height="20" rx="10" fill="var(--accent-2-soft)"/>
    <text x="434" y="86" fill="var(--accent-2)" font-size="11.5" font-weight="700" font-family="ui-monospace, monospace">Core ABI v6 (lmflow/flow.h)</text>

    <!-- Engine Layer -->
    <rect x="20" y="100" width="780" height="72" rx="10" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="1.5"/>
    <text x="38" y="123" fill="var(--accent)" font-size="11.5" font-weight="700" font-family="ui-monospace, monospace">PURE-RUST ENGINE (lmflow-core)</text>
    <text x="38" y="143" fill="var(--fg)" font-size="13.5" font-weight="600" font-family="system-ui, sans-serif">Lock-Ordered Scheduler  &middot;  ThreadPool &amp; Delegating Executors  &middot;  Input Policies (Sync / Immediate / Batch)</text>
    <text x="38" y="161" fill="var(--fg-muted)" font-size="12.2" font-family="system-ui, sans-serif">Zero-Copy Arc Packets &amp; Buffer Pool  &middot;  Bounded Backpressure  &middot;  Static Contract Probing  &middot;  --trace &amp; --diag-dot</text>

    <!-- Arrow 2 -->
    <line x1="410" y1="172" x2="410" y2="200" stroke="var(--accent)" stroke-width="2" marker-end="url(#arrow-amber)"/>
    <rect x="424" y="176" width="278" height="20" rx="10" fill="var(--accent-soft)"/>
    <text x="434" y="190" fill="var(--accent)" font-size="11.5" font-weight="700" font-family="ui-monospace, monospace">Plugin ABI v3 (lmflow/plugin.h)</text>

    <!-- Kernels Layer -->
    <rect x="20" y="204" width="182" height="48" rx="9" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.2"/>
    <text x="111" y="225" text-anchor="middle" fill="var(--fg)" font-size="13" font-weight="700" font-family="system-ui, sans-serif">Rust Kernels</text>
    <text x="111" y="242" text-anchor="middle" fill="var(--fg-muted)" font-size="11.5" font-family="ui-monospace, monospace">trait Kernel</text>

    <rect x="219" y="204" width="182" height="48" rx="9" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.2"/>
    <text x="310" y="225" text-anchor="middle" fill="var(--fg)" font-size="13" font-weight="700" font-family="system-ui, sans-serif">C++ Kernels</text>
    <text x="310" y="242" text-anchor="middle" fill="var(--fg-muted)" font-size="11.5" font-family="ui-monospace, monospace">flow.hpp &middot; 26 built-ins</text>

    <rect x="418" y="204" width="182" height="48" rx="9" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.2"/>
    <text x="509" y="225" text-anchor="middle" fill="var(--fg)" font-size="13" font-weight="700" font-family="system-ui, sans-serif">Python Kernels</text>
    <text x="509" y="242" text-anchor="middle" fill="var(--fg-muted)" font-size="11.5" font-family="ui-monospace, monospace">@lmflow.kernel</text>

    <rect x="617" y="204" width="183" height="48" rx="9" fill="var(--accent-2-soft)" stroke="var(--accent-2)" stroke-width="1.3"/>
    <text x="708" y="225" text-anchor="middle" fill="var(--fg)" font-size="13" font-weight="700" font-family="system-ui, sans-serif">Out-of-Tree Plugins</text>
    <text x="708" y="242" text-anchor="middle" fill="var(--accent-2)" font-size="11.5" font-family="ui-monospace, monospace">ONNX &middot; NCNN &middot; Llama &middot; TTS</text>
  </svg>
</div>

## API Reference &amp; Ecosystem

<div class="cards">
  <a href="rust/">
    <span class="card-badge">Pure Rust</span>
    <strong>Rust API</strong>
    <span>The <code>lmflow</code> engine crate: <code>Graph</code>, <code>Packet</code>, <code>Mat</code>, <code>trait Kernel</code>, and <code>KernelRunner</code>. Tracks <code>main</code> (released crate on docs.rs).</span>
  </a>
  <a href="cpp/">
    <span class="card-badge">Core ABI v6</span>
    <strong>C / C++ &amp; Plugin Guide</strong>
    <span><code>flow.h</code>, header-only <code>flow.hpp</code> / <code>mat.hpp</code> / <code>gpu_buffer.hpp</code>, unified <code>lmflow_load_plugin()</code>, OpenCV/Vulkan adapters, and mobile Prefab AAR / XCFramework.</span>
  </a>
  <a href="python/">
    <span class="card-badge">pylmflow</span>
    <strong>Python API</strong>
    <span>Graphs, <code>@lmflow.kernel</code>, DLPack v0.8/v1.0 zero-copy interop, live <code>update_node_options()</code>, async event streams, and optional FFmpeg 7.x media kernels.</span>
  </a>
  <a href="deep-dive/">
    <span class="card-badge">Architecture</span>
    <strong>Engineering Deep Dive</strong>
    <span>Why Rust + C ABI v6 without Bazel, concurrency hardening under TSan/Miri, and full benchmark methodology.</span>
  </a>
  <a href="https://github.com/lmflow-ai/lmflow-onnx">
    <span class="card-badge">Flagship Demo</span>
    <strong>lmflow-onnx Pipeline</strong>
    <span>Real-time ONNX Runtime vision graph with <code>type: route</code> branching, Python prototype &rarr; native CLI deployment, and 4-arm benchmarks.</span>
  </a>
  <a href="https://github.com/lmflow-ai/lmflow-whisper">
    <span class="card-badge">Audio AI</span>
    <strong>lmflow-whisper Plugin</strong>
    <span>Streaming Silero VAD + <code>whisper.cpp</code> transcription with <code>type: route</code>, <code>on_error: skip</code>, and <code>--trace</code> RTF/RSS benchmarks.</span>
  </a>
  <a href="https://github.com/lmflow-ai/lmflow-ncnn">
    <span class="card-badge">Edge / Mobile</span>
    <strong>lmflow-ncnn Plugin</strong>
    <span>Tencent NCNN inference as a dynamic desktop plugin and Android <code>arm64-v8a</code> static archive with same-YAML Python &rarr; CLI parity.</span>
  </a>
  <a href="https://github.com/lmflow-ai/lmflow-llama">
    <span class="card-badge">LLM &amp; VLM</span>
    <strong>lmflow-llama Plugin</strong>
    <span><code>llama.cpp</code> GGUF text LLM + <code>mtmd</code> VLM with <code>LMFlowGpuBuffer</code> zero-copy input, cooperative low-TTFT token streaming, and <code>PromptTemplate</code>.</span>
  </a>
  <a href="https://github.com/lmflow-ai/lmflow-tts">
    <span class="card-badge">Streaming TTS</span>
    <strong>lmflow-tts Plugin</strong>
    <span><code>sherpa-onnx</code> neural TTS (Kokoro / Piper VITS / Matcha) + offline synth with cooperative PCM streaming and live barge-in, powering the single-YAML See + Hear + Think + Speak demo.</span>
  </a>
  <a href="https://github.com/lmflow-ai/lmflow-plugin-template">
    <span class="card-badge">Template Repo</span>
    <strong>5-Minute Plugin Template</strong>
    <span>Build an out-of-tree C++17 Plugin ABI v3 library against a prebuilt SDK tarball with <code>KernelRunner</code> tests and CI.</span>
  </a>
</div>

## Quick Start

<!-- tabs -->
<!-- tab: CLI & Introspection -->
Install the prebuilt native CLI &amp; C/C++ SDK in one command (SHA-256 verified), then inspect plugins, validate graphs offline, and profile bottlenecks:

```bash
# 0. One-line install (Linux x86_64/aarch64 & macOS arm64; Windows: irm https://lmflow-ai.github.io/lmflow/install.ps1 | iex)
curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh

# 1. Install prebuilt official plugins (SHA-256 + Plugin ABI v3 verified)
lmflow plugin search
lmflow plugin install lmflow-onnx

# 2. Discover loaded kernels and machine-readable port contracts
lmflow kernels --json --contracts

# 3. Validate YAML, contracts, and task parameters without starting threads
lmflow check-config pipeline.yaml --json -- threads=2 queue_size=16

# 4. Execute natively with live --ui inspector (or opt-in --ui-control) + Perfetto --trace + --diag-dot heatmap
lmflow run pipeline.yaml --ui 127.0.0.1:8080 --json --trace trace.json --diag-dot diag.dot -- \
  threads=2 queue_size=16
```

<!-- tab: Python -->
Install prebuilt wheels (Linux x86_64/aarch64, macOS arm64 &amp; Windows x64; optional FFmpeg 7.x plugins &amp; DLPack zero-copy included):

```bash
pip install pylmflow
```

```python
import lmflow

# Optional: load any out-of-tree C++ Plugin ABI v3 library directly in Python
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
print(out.next(timeout=5.0).as_int())  # 42
g.close_all_inputs()
g.wait_done(timeout=5.0)
```

<!-- tab: Rust -->
The crates.io `lmflow` crate is the **pure-Rust engine** — no C++ compiler required:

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

register_kernel::<Double>("Double")?;
let graph = Graph::from_yaml(yaml)?;
```

<!-- tab: C++ & Out-of-Tree Plugin -->
Consume a released SDK tarball (`lmflow-v0.9.0-<platform>.tar.gz`) with standard CMake — no monorepo checkout needed:

```cmake
find_package(lmflow REQUIRED)

# Build a runtime-loadable Plugin ABI v3 shared library in 3 lines:
lmflow_add_plugin(my_plugin SOURCES my_kernel.cc)
# Or embed core + static bundled kernels into a native host:
# target_link_libraries(my_app PRIVATE lmflow::kernels)
```

```cpp
#include "lmflow/plugin.hpp"

class ScaleKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetI64(0);
    c.OutputSetI64(0);
  }
  lmflow::Status Process(lmflow::Context& cc) override {
    int64_t v = 0;
    if (cc.Input(0).GetI64(&v) != LMFLOW_OK) return lmflow::Status::InvalidArg("expected i64");
    return cc.EmitI64(0, v * 2);
  }
};
```
<!-- /tabs -->

## Flagship Demo: Same-YAML ONNX Vision Pipeline

[`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx) demonstrates the full **Python prototype &rarr; zero-Python native CLI** loop using an out-of-tree ONNX Runtime plugin and declarative `type: route` confidence branching:

<div class="diagram-frame">
  <svg viewBox="0 0 820 132" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ONNX vision pipeline: ImageSequenceRead feeds OnnxDetect into a confidence route node that branches to OnnxDrawBoxes + ImageSequenceWrite and OnnxJsonSink.">
    <defs>
      <marker id="p-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--fg-muted)"/>
      </marker>
    </defs>
    <rect x="14" y="42" width="142" height="48" rx="8" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.3"/>
    <text x="85" y="64" text-anchor="middle" fill="var(--fg)" font-size="12.5" font-weight="700" font-family="system-ui, sans-serif">ImageSequenceRead</text>
    <text x="85" y="80" text-anchor="middle" fill="var(--fg-muted)" font-size="11" font-family="ui-monospace, monospace">built-in plugin</text>

    <line x1="156" y1="66" x2="188" y2="66" stroke="var(--fg-muted)" stroke-width="1.6" marker-end="url(#p-arrow)"/>

    <rect x="192" y="42" width="136" height="48" rx="8" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="1.4"/>
    <text x="260" y="64" text-anchor="middle" fill="var(--fg)" font-size="12.5" font-weight="700" font-family="system-ui, sans-serif">OnnxDetect</text>
    <text x="260" y="80" text-anchor="middle" fill="var(--accent)" font-size="11" font-family="ui-monospace, monospace">ONNX Runtime</text>

    <line x1="328" y1="66" x2="360" y2="66" stroke="var(--fg-muted)" stroke-width="1.6" marker-end="url(#p-arrow)"/>

    <rect x="364" y="42" width="128" height="48" rx="8" fill="var(--accent-2-soft)" stroke="var(--accent-2)" stroke-width="1.4"/>
    <text x="428" y="64" text-anchor="middle" fill="var(--fg)" font-size="12.5" font-weight="700" font-family="system-ui, sans-serif">type: route</text>
    <text x="428" y="80" text-anchor="middle" fill="var(--accent-2)" font-size="11" font-family="ui-monospace, monospace">confidence &ge; th</text>

    <path d="M 492 58 C 516 58, 516 32, 536 32" stroke="var(--fg-muted)" stroke-width="1.6" fill="none" marker-end="url(#p-arrow)"/>
    <path d="M 492 74 C 516 74, 516 100, 536 100" stroke="var(--fg-muted)" stroke-width="1.6" fill="none" marker-end="url(#p-arrow)"/>

    <rect x="540" y="10" width="124" height="44" rx="8" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.3"/>
    <text x="602" y="30" text-anchor="middle" fill="var(--fg)" font-size="12" font-weight="700" font-family="system-ui, sans-serif">OnnxDrawBoxes</text>
    <text x="602" y="45" text-anchor="middle" fill="var(--fg-muted)" font-size="10.5" font-family="ui-monospace, monospace">high-conf branch</text>

    <line x1="664" y1="32" x2="684" y2="32" stroke="var(--fg-muted)" stroke-width="1.6" marker-end="url(#p-arrow)"/>

    <rect x="688" y="10" width="120" height="44" rx="8" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.3"/>
    <text x="748" y="30" text-anchor="middle" fill="var(--fg)" font-size="11.5" font-weight="700" font-family="system-ui, sans-serif">ImageSeqWrite</text>
    <text x="748" y="45" text-anchor="middle" fill="var(--fg-muted)" font-size="10.5" font-family="ui-monospace, monospace">annotated frames</text>

    <rect x="540" y="78" width="268" height="44" rx="8" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.3"/>
    <text x="674" y="98" text-anchor="middle" fill="var(--fg)" font-size="12" font-weight="700" font-family="system-ui, sans-serif">OnnxJsonSink</text>
    <text x="674" y="113" text-anchor="middle" fill="var(--fg-muted)" font-size="10.5" font-family="ui-monospace, monospace">structured detections + on_error: skip audit</text>
  </svg>
</div>

| Platform (GitHub Actions CI) | Python Threaded | LMFlow Native CLI (0 Python) | Measured Gain |
|---|---:|---:|---|
| **Linux x86_64** (`ubuntu-latest`) | 709.4 FPS &middot; 5.57 ms p95 &middot; 60.4 MiB RSS | **2,333.3 FPS** &middot; **0.32 ms p95** &middot; **39.6 MiB RSS** | **3.29&times; FPS**, 17.4&times; lower p95, 34% less RSS |
| **macOS arm64** (`macos-15`) | 642.9 FPS &middot; 14.74 ms p95 &middot; 48.4 MiB RSS | **1,181.4 FPS** &middot; **0.48 ms p95** &middot; **21.2 MiB RSS** | **1.84&times; FPS**, 30.7&times; lower p95, 56% less RSS |

## When to Choose LMFlow

| Dimension | **LMFlow** | MediaPipe | GStreamer | Pure Python (`threading`) |
|---|---|---|---|---|
| **Build system** | Cargo / CMake / prebuilt SDKs (**no Bazel / Protobuf**) | Bazel + Protobuf monorepo | Meson / CGLib plugin ecosystem | `pip` only |
| **Cross-language kernels** | Rust, C++, Python &amp; out-of-tree plugins on one C ABI v6 | C++ core; Python wrappers | C / Rust plugins; Python via GI | Python (GIL-bound) |
| **Python &rarr; Native migration** | Prototype in Python, deploy **exact same YAML** on native CLI | Rewrite / repackage calculators | Separate bindings &amp; pipeline glue | Must rewrite pipeline in C++/Rust |
| **Contract &amp; profiling loop** | Static `GetContract` probing (`--contracts`), `--trace`, `--diag-dot` | Graph validation + tracer | `GST_DEBUG` / dot dumps | Ad-hoc logging &amp; manual timers |
| **Best fit** | Edge / on-device multimodal &amp; AI pipelines needing low tail latency | Teams already standardized on Google Bazel / MediaPipe Tasks | Broadcast, RTSP/WebRTC streaming &amp; hardware codec muxing | Quick scripts or single-model batch jobs |

## Core Engine Capabilities

<div class="cards">
  <div class="feature-card">
    <span class="card-badge">Scheduling</span>
    <strong>5 Input Policies + Back Edges</strong>
    <span><code>sync</code>, <code>immediate</code>, <code>fixed_size</code>, <code>sync_set</code>, and <code>batch</code>, plus <code>back_edges</code> registers for cyclic feedback loops and declarative <code>rate: N</code> source pacing.</span>
  </div>
  <div class="feature-card">
    <span class="card-badge">Reliability</span>
    <strong>Fault Isolation &amp; Loud Errors</strong>
    <span>Node-level <code>on_error: skip</code> keeps long-running pipelines alive past bad frames while advancing watermarks; unsupported config fails loudly at build time.</span>
  </div>
  <div class="feature-card">
    <span class="card-badge">Observability &amp; Live Control</span>
    <strong>Zero-Downtime Tuning &amp; Replay</strong>
    <span><code>lmflow run --ui-control</code> live option/route updates with atomic rollback, mid-stream barge-in, <code>lmflow-record</code> deterministic capture/replay, Perfetto <code>--trace</code>, and Agent Skills.</span>
  </div>
  <div class="feature-card">
    <span class="card-badge">Zero-Copy</span>
    <strong>Cross-Plugin GPU &amp; DLPack</strong>
    <span><code>LMFlowGpuBuffer</code> (<code>VkBuffer</code> / <code>DMA-BUF</code> / <code>AHardwareBuffer</code> / <code>IOSurface</code> / <code>cl_mem</code>) cuts end-to-end GPU pipeline latency up to 56.9%, plus Python DLPack v0.8/v1.0 for PyTorch, JAX &amp; CuPy.</span>
  </div>
</div>

## Where Next

- [Rust API Reference](rust/) &middot; [docs.rs/lmflow](https://docs.rs/lmflow) (published crate)
- [C / C++ &amp; Plugin Guide](cpp/) &middot; [Python API Reference](python/)
- [Engineering Deep Dive](deep-dive/) &middot; [Authoritative Design Document (中文)](design/)
- [Installation Channels](https://github.com/lmflow-ai/lmflow/blob/main/docs/installation.md) &middot; [Runtime Control Plane](https://github.com/lmflow-ai/lmflow/blob/main/docs/runtime-control-plane.md) &middot; [GPU Zero-Copy Benchmarks](https://github.com/lmflow-ai/lmflow/blob/main/docs/benchmarks/gpu-zero-copy.md) &middot; [Voice Assistant Demo](https://github.com/lmflow-ai/lmflow/blob/main/docs/demos/voice-assistant.md)
- [Source on GitHub](https://github.com/lmflow-ai/lmflow) &middot; [Roadmap](https://github.com/lmflow-ai/lmflow/blob/main/ROADMAP.md) &middot; [Platform Support Tiers](https://github.com/lmflow-ai/lmflow/blob/main/docs/support-tiers.md)
