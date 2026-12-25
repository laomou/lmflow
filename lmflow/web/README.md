# @lmflow/web

WebAssembly SDK for the pure-Rust [LMFlow](../core) streaming dataflow engine.

Consistent with `lmflow/core`, `@lmflow/web` ships **zero built-in business kernels**: it exposes the complete LMFlow scheduling engine (including native `type: route` and `type: block` nodes, contracts, subgraphs, backpressure, Chrome Trace, and Graphviz DOT diagnostics) while kernels are supplied dynamically in JavaScript/TypeScript via `registerKernel()` or linked from downstream Rust crates.

## Features

- **Pure-Rust Engine in WASM** — ~891 KB raw / ~363 KB gzipped (`wasm-opt -Oz`), zero C++ / Emscripten / `SharedArrayBuffer` / COOP-COEP requirements.
- **Zero-Copy WASM Linear Memory Views** (`@lmflow/web/zero-copy`) — `WasmLinearBuffer` allocates 8-byte-aligned buffers directly inside WASM memory; `viewBytes()` / `viewClamped()` / `viewTypedArray()` expose live views; `mutateInPlace()` uses LMFlow Copy-on-Write with zero copies when `refCount === 1`.
- **Dynamic JS/TS Kernels & Unit Test Harness** — register stateless functions, stateful classes, or factories with full `Contract` and `Context` APIs, and test them standalone via `KernelRunner`.
- **Web Worker Async Driver** (`@lmflow/web/worker`) — run graphs off the main UI thread (works in both Browser Dedicated Web Workers and Node.js `worker_threads`) with bidirectional Transferable `ArrayBuffer` transport.
- **Browser Camera & VideoFrame Adapter** (`@lmflow/web/media`) — `CameraStream` (`getUserMedia` + `requestVideoFrameCallback` + in-flight drop backpressure), `videoFrameToPacket()` (direct `VideoFrame.copyTo` into WASM linear memory), and `renderPacketToCanvas()`.
- **Async Inference Bridge** (`@lmflow/web/async`) — `AsyncStagePipeline` with `createGraphStage()`, `createOnnxStage()` (ONNX Runtime Web), and `createWebGpuStage()` (WebGPU compute) adapters.

## Quick Start

```js
import { initLmflow, registerKernel, Graph, Packet } from "@lmflow/web";

await initLmflow();

registerKernel("Scale", (ctx) => {
  const pkt = ctx.input(0);
  const factor = ctx.optionF64("factor", 2.0);
  ctx.emit(0, Packet.f64(pkt.asF64() * factor, pkt.timestamp));
});

const graph = Graph.fromYaml(`
input_ports: [x]
output_ports: [y]
nodes:
  - name: scale
    kernel: Scale
    input_ports: [x]
    output_ports: [y]
    options:
      factor: 3.5
`);

const poller = graph.addPoller("y");
graph.start();

graph.send("x", Packet.f64(10, 1000n));
graph.pumpAll();

const out = poller.tryNext();
console.log(out.asF64()); // 35
out.dispose();
poller.dispose();
graph.close();
```

## Building WASM & Running Tests

```bash
# Build dist/pkg-web and dist/pkg-node (requires wasm32-unknown-unknown + wasm-bindgen-cli)
./scripts/build.sh

# Run full Node.js test suite (core, zero-copy, JS kernels, real worker_threads, async ORT/WebGPU bridge)
npm test
```
