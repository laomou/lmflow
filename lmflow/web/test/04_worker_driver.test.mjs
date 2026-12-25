import test from "node:test";
import assert from "node:assert/strict";
import { DType, WorkerGraphClient } from "../src/worker_client.mjs";

test("WorkerGraphClient runs LMFlow WASM graph on a real OS worker_thread with Transferable buffers", async () => {
  const client = await WorkerGraphClient.create();
  try {
    const kernelsUrl = new URL("./fixtures/image_kernels.mjs", import.meta.url);
    const { registeredKernels } = await client.loadKernelModule(kernelsUrl);
    assert.ok(registeredKernels.includes("JsRgbaToGray"));
    assert.ok(registeredKernels.includes("JsSobelEdge"));

    const yaml = `
trace_capacity: 64
input_ports: [rgba]
output_ports: [edges]
nodes:
  - name: to_gray
    kernel: JsRgbaToGray
    input_ports: [rgba]
    output_ports: [gray]
  - name: sobel
    kernel: JsSobelEdge
    input_ports: [gray]
    output_ports: [edges]
    options:
      gain: 1.5
`;

    const info = await client.createGraph(yaml, { subscribePorts: ["edges"] });
    assert.deepEqual(info.nodeNames, ["to_gray", "sobel"]);
    await client.start();

    const received = [];
    const unsub = client.onOutput("edges", (pkt) => {
      received.push(pkt);
    });

    // Create a 32x24 RGBA image with a crisp vertical white step edge at x=16
    const w = 32;
    const h = 24;
    const rgba = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = x >= 16 ? 255 : 0;
        const idx = (y * w + x) * 4;
        rgba[idx] = v;
        rgba[idx + 1] = v;
        rgba[idx + 2] = v;
        rgba[idx + 3] = 255;
      }
    }

    // Transfer ownership of rgba.buffer to the worker with zero copies
    const res = await client.send(
      "rgba",
      {
        kind: "buffer",
        data: rgba,
        shape: [h, w, 4],
        dtype: DType.U8,
        ts: 5000n,
      },
      { transfer: true }
    );

    assert.equal(rgba.buffer.byteLength, 0, "Input ArrayBuffer must be detached after Transferable postMessage");
    assert.ok(res.steps >= 2);
    assert.equal(received.length, 1);

    const outPkt = received[0];
    assert.equal(outPkt.kind, "buffer");
    assert.deepEqual(outPkt.shape, [h, w, 4]);
    assert.equal(outPkt.ts, 5000n);
    assert.equal(outPkt.metadata.format, "rgba8");

    const outBytes = new Uint8Array(outPkt.buffer, outPkt.byteOffset, outPkt.byteLength);
    // Edge pixel at (16, 12) should be strongly bright; flat interior at (4, 12) should be 0
    const edgeIdx = (12 * w + 16) * 4;
    const flatIdx = (12 * w + 4) * 4;
    assert.ok(outBytes[edgeIdx] > 200, `Expected bright Sobel edge, got ${outBytes[edgeIdx]}`);
    assert.equal(outBytes[flatIdx], 0, "Flat region must have zero gradient");

    const stats = await client.allNodeStats();
    assert.equal(stats.length, 2);
    assert.equal(stats[0].processed, 1);
    assert.equal(stats[1].processed, 1);

    const dot = await client.toDot("diagnostics");
    assert.ok(dot.includes("to_gray") && dot.includes("sobel"));
    const trace = JSON.parse(await client.toChromeTrace());
    assert.ok(trace.traceEvents.length >= 2);

    unsub();
  } finally {
    await client.terminate();
  }
});
