import test from "node:test";
import assert from "node:assert/strict";
import * as lmflow from "../src/index.mjs";
import { WorkerGraphClient } from "../src/worker_client.mjs";
import { PRESET_GRAPHS, registerKernels } from "../../examples/web/browser_demo/kernels.mjs";

function makeTestRgba(w, h) {
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = x >= w / 2 ? 240 : 20;
      const i = (y * w + x) * 4;
      rgba[i] = v;
      rgba[i + 1] = v;
      rgba[i + 2] = v;
      rgba[i + 3] = 255;
    }
  }
  return rgba;
}

test("Browser demo presets run cleanly on main thread with pure-JS kernels", async () => {
  await lmflow.initLmflow();
  registerKernels(lmflow);

  const w = 16;
  const h = 12;
  const rgba = makeTestRgba(w, h);

  for (const [name, yaml] of Object.entries(PRESET_GRAPHS)) {
    const graph = lmflow.Graph.fromYaml(yaml);
    const poller = graph.addPoller("out");
    graph.start();

    const pkt = lmflow.Packet.buffer(rgba, [h, w, 4], lmflow.DType.U8, 1000n);
    const { outputs } = graph.runFrame("rgba", pkt, poller, { take: true });
    pkt.dispose();

    assert.equal(outputs.length, 1, `Preset ${name} must produce 1 frame`);
    assert.deepEqual(outputs[0].bufferShape, [h, w, 4]);
    outputs[0].dispose();

    const trace = JSON.parse(graph.toChromeTrace());
    assert.ok(Array.isArray(trace.traceEvents) && trace.traceEvents.length > 0);
    poller.dispose();
    graph.close();
  }
});

test("Browser demo kernels.mjs loads and runs inside WorkerGraphClient", async () => {
  const client = await WorkerGraphClient.create();
  try {
    const url = new URL("../../examples/web/browser_demo/kernels.mjs", import.meta.url);
    const { registeredKernels } = await client.loadKernelModule(url);
    assert.ok(registeredKernels.includes("DemoSobelEdge"));
    assert.ok(registeredKernels.includes("DemoInvertInPlace"));

    await client.createGraph(PRESET_GRAPHS.sobel_invert, { subscribePorts: ["out"] });
    await client.start();

    const outputs = [];
    client.onOutput("out", (pkt) => outputs.push(pkt));

    const w = 16;
    const h = 12;
    const rgba = makeTestRgba(w, h);
    await client.send(
      "rgba",
      { kind: "buffer", data: rgba, shape: [h, w, 4], dtype: lmflow.DType.U8, ts: 42n },
      { transfer: true }
    );
    assert.equal(outputs.length, 1);
    assert.deepEqual(outputs[0].shape, [h, w, 4]);
  } finally {
    await client.terminate();
  }
});
