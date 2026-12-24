# lmflow

[![crates.io](https://img.shields.io/crates/v/lmflow.svg?logo=rust)](https://crates.io/crates/lmflow)
[![docs.rs](https://docs.rs/lmflow/badge.svg)](https://docs.rs/lmflow)
[![ci](https://github.com/lmflow-ai/lmflow/actions/workflows/ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow/actions/workflows/ci.yml)
[![macos-ci](https://github.com/lmflow-ai/lmflow/actions/workflows/macos-ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow/actions/workflows/macos-ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/lmflow-ai/lmflow/blob/main/LICENSE)

A **real-time multimodal and AI dataflow-graph compute engine**: a **pure-Rust** scheduler behind a frozen **Core ABI v6** and versioned **Plugin ABI v3**. Computation is described as a directed graph — nodes are **kernels**, and immutable reference-counted **timestamped packets** flow along the edges.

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
let g = Graph::from_yaml(yaml)?;
```

## Install

```sh
cargo add lmflow
```

**No C++ toolchain required.** Kernels are decoupled from the engine: write them in Rust with `trait Kernel` + `register_kernel`, or dynamically load out-of-tree C++/AI plugins via `lmflow_load_plugin` / `lmflow_verify_plugin` (Plugin ABI v3) or register C++/Python kernels via `lmflow_register_kernel` (Core ABI v6) — the registry is language-agnostic, and the engine never depends on what language a kernel is written in.

Full documentation: <https://docs.rs/lmflow> (this crate) · <https://lmflow-ai.github.io/lmflow/> (portal: Install · Rust · C/C++ · Python · Control Plane · GPU Zero-Copy · Deep Dive).

### Built-in Rust kernels

Two structural kernels are registered automatically on graph construction — no setup call needed:

| Name | What it does | Ports |
|---|---|---|
| `PassThrough` | zero-copy forward (wiring / placeholder) | 1 → 1, any type |
| `Sink` | consume only, so a branch can terminate itself | 1 → 0, any type |

Both are **purely structural, with no assumptions about the payload**. Fan-out needs no kernel either — one edge feeds multiple consumers natively via `Arc` zero-copy forwarding.

### Declared in YAML, not in your kernels

Topology, threading, routing, and flow-control policy live in YAML configuration, not kernel code:

| Field | What it does |
|---|---|
| `executors` | thread pools (`ThreadPoolExecutor`, `DelegatingExecutor`), with optional CPU `affinity` and real-time `priority` |
| `input_policy` | per node: `sync` (timestamp-aligned), `immediate`, `fixed_size` (bounded, drops oldest), `sync_set`, and deadline-bounded `batch` (`max_wait_ms`) |
| `sticky_inputs` | non-consuming capacity-1 latest-value cache for multi-rate sensor/control fusion |
| `type: route` / `block` | zero-code declarative conditional routing and inline linear SISO fusion |
| `on_error` | `abort` (default) or `skip` — drop the offending packet, advance downstream timestamp bounds, count and warn instead of killing the pipeline |
| `rate` | source pacing in Hz; the engine maintains cadence without sleep loops in kernel code |
| `back_edges` | turn an input port into a latest-value register excluded from readiness, alignment, and termination for cyclic feedback loops |
| `subgraphs` / `type` / `include` | reusable subgraphs composed and inlined at graph-build time |
| `watchdog_ms`, `stats`, `max_queued_*` | slow-callback warnings, tiered runtime diagnostics, Chrome/Perfetto trace export, global backpressure watermarks |

### Runtime control plane & streaming primitives

- **Zero-downtime live options (`Graph::update_node_options`, `Kernel::on_options_updated`)**: merge-patch or replace per-node and `block`-stage options (immediately or scheduled at `effective_ts`) with atomic rollback on kernel rejection, monotonic option versions, and zero dropped frames.
- **Cooperative 1-to-N streaming & mid-stream barge-in**: kernels call `KernelCtx::continue_streaming()` to flush tokens/audio chunks incrementally and inspect live option updates between steps to interrupt generation immediately without restarting the graph.
- **Reusable graph lifecycle**: `Graph::reset()` returns a terminated graph to a startable state while keeping initialized kernel state (e.g., loaded ML weights) alive.
- **Static contract probing & observability**: `probe_kernel_contract()` validates port types and side packets before execution; per-node stats, `Graph::to_dot()` latency/backpressure heat maps, and Chrome Trace export cover profiling.
- **Fail-loud validation**: unsupported or inconsistent configuration is rejected at graph construction rather than silently ignored.

The same pure-Rust engine backs the standalone `lmflow` CLI, C/C++ SDK (`#include "lmflow/flow.h"`, `flow.hpp`, `gpu_buffer.hpp`), Python (`pip install pylmflow`, including zero-copy DLPack v0.8/v1.0), Android Prefab AAR + Kotlin SDK, Apple `CLmFlow.xcframework` + SwiftPM, HarmonyOS NAPI demos, and out-of-tree Plugin ABI v3 AI runtimes (ONNX Runtime, NCNN, whisper.cpp, llama.cpp, sherpa-onnx TTS). See the [repository](https://github.com/lmflow-ai/lmflow) for the native SDK and the 26 bundled C++ kernels.

License: [Apache-2.0](https://github.com/lmflow-ai/lmflow/blob/main/LICENSE).
