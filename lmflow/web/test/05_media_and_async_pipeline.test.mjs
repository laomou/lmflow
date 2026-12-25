import test from "node:test";
import assert from "node:assert/strict";
import {
  DType,
  Graph,
  Packet,
  WasmLinearBuffer,
  initLmflow,
  registerKernel,
} from "../src/index.mjs";
import {
  imageDataToPacket,
  renderPacketToCanvas,
  videoFrameToPacket,
  writeRgbaToPacket,
} from "../src/media.mjs";
import {
  AsyncStagePipeline,
  createGraphStage,
  createOnnxStage,
  createWebGpuStage,
} from "../src/async_pipeline.mjs";

test("Media adapters: writeRgbaToPacket, VideoFrame zero-copy copyTo, and renderPacketToCanvas", async () => {
  await initLmflow();

  const w = 4;
  const h = 3;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = 100;
    rgba[i + 1] = 150;
    rgba[i + 2] = 200;
    rgba[i + 3] = 255;
  }

  const pkt = imageDataToPacket({ data: rgba, width: w, height: h }, 777n);
  assert.deepEqual(pkt.bufferShape, [h, w, 4]);
  assert.equal(pkt.getMetadata("width"), w);
  assert.equal(pkt.getMetadata("format"), "rgba8");

  // Mock WebCodecs VideoFrame supporting direct RGBA copyTo into WASM linear memory
  let frameClosed = false;
  let copyToCalledDirectly = false;
  const mockVideoFrame = {
    codedWidth: w,
    codedHeight: h,
    displayWidth: w,
    displayHeight: h,
    timestamp: 9000,
    allocationSize({ format }) {
      assert.equal(format, "RGBA");
      return w * h * 4;
    },
    async copyTo(dest, { format }) {
      assert.equal(format, "RGBA");
      copyToCalledDirectly = true;
      dest.set(rgba);
      return [{ offset: 0, stride: w * 4 }];
    },
    close() {
      frameClosed = true;
    },
  };

  const vfPkt = await videoFrameToPacket(mockVideoFrame, { closeFrame: true });
  assert.equal(copyToCalledDirectly, true);
  assert.equal(frameClosed, true);
  assert.equal(vfPkt.timestamp, 9000n);
  assert.deepEqual(Array.from(vfPkt.viewBytes().slice(0, 4)), [100, 150, 200, 255]);

  // Mock 2D canvas context for renderPacketToCanvas
  let renderedImg = null;
  const mockCtx = {
    canvas: { width: 0, height: 0 },
    createImageData(cw, ch) {
      return { width: cw, height: ch, data: new Uint8ClampedArray(cw * ch * 4) };
    },
    putImageData(img) {
      renderedImg = img;
    },
  };
  const renderedInfo = renderPacketToCanvas(vfPkt, mockCtx);
  assert.deepEqual(renderedInfo, { width: w, height: h, channels: 4 });
  assert.equal(mockCtx.canvas.width, w);
  assert.deepEqual(Array.from(renderedImg.data.slice(0, 4)), [100, 150, 200, 255]);

  // Grayscale [H, W] rendering expands to RGBA
  const grayPkt = Packet.allocBuffer([2, 2], DType.U8, (u8) => u8.set([10, 20, 30, 40]));
  renderPacketToCanvas(grayPkt, mockCtx);
  assert.deepEqual(Array.from(renderedImg.data.slice(0, 8)), [10, 10, 10, 255, 20, 20, 20, 255]);

  pkt.dispose();
  vfPkt.dispose();
  grayPkt.dispose();
});

test("AsyncStagePipeline composes WASM Preprocess Graph -> ONNX Runtime Web -> WASM Postprocess Graph", async () => {
  await initLmflow();

  // Preprocess kernel: RGBA [2, 2, 4] U8 -> mean normalized RGB [1, 3] F32
  registerKernel("RgbaToMeanRgb", (ctx) => {
    const pkt = ctx.input(0);
    const bytes = pkt.viewBytes();
    const pixels = bytes.length / 4;
    let r = 0, g = 0, b = 0;
    for (let i = 0; i < bytes.length; i += 4) {
      r += bytes[i];
      g += bytes[i + 1];
      b += bytes[i + 2];
    }
    const out = Packet.allocBuffer(
      [1, 3],
      DType.F32,
      (f32) => {
        f32[0] = r / (pixels * 255);
        f32[1] = g / (pixels * 255);
        f32[2] = b / (pixels * 255);
      },
      pkt.timestamp
    );
    ctx.emitTake(0, out);
    out.dispose();
    pkt.dispose();
  });

  // Postprocess kernel: logits [1, 3] F32 -> argmax class i64 with confidence metadata
  registerKernel("ArgMaxClass", (ctx) => {
    const pkt = ctx.input(0);
    const logits = pkt.viewTypedArray();
    let bestIdx = 0;
    let bestVal = logits[0];
    for (let i = 1; i < logits.length; i++) {
      if (logits[i] > bestVal) {
        bestVal = logits[i];
        bestIdx = i;
      }
    }
    const out = Packet.i64(bestIdx, pkt.timestamp).setMetadataF64("score", bestVal);
    ctx.emitTake(0, out);
    out.dispose();
    pkt.dispose();
  });

  const preGraph = Graph.fromYaml(`
input_ports: [rgba]
output_ports: [tensor]
nodes:
  - name: pre
    kernel: RgbaToMeanRgb
    input_ports: [rgba]
    output_ports: [tensor]
`);
  const prePoller = preGraph.addPoller("tensor");
  preGraph.start();

  const postGraph = Graph.fromYaml(`
input_ports: [logits]
output_ports: [pred]
nodes:
  - name: post
    kernel: ArgMaxClass
    input_ports: [logits]
    output_ports: [pred]
`);
  const postPoller = postGraph.addPoller("pred");
  postGraph.start();

  // Mock onnxruntime-web API
  class MockOrtTensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
      this.disposed = false;
    }
    dispose() {
      this.disposed = true;
    }
  }
  const mockOrtSession = {
    async run(feeds) {
      await new Promise((r) => setTimeout(r, 5));
      const rgb = feeds.input_rgb.data;
      // Amplify green channel so green-dominant image predicts class 1
      return {
        logits: new MockOrtTensor("float32", new Float32Array([rgb[0], rgb[1] * 2.0, rgb[2]]), [1, 3]),
      };
    },
  };

  const pipeline = new AsyncStagePipeline(
    [
      createGraphStage({
        name: "wasm-preprocess",
        graph: preGraph,
        pollers: { tensor: prePoller },
        defaultInputPort: "rgba",
        defaultOutputPort: "tensor",
      }),
      createOnnxStage({
        name: "ort-web",
        session: mockOrtSession,
        ort: { Tensor: MockOrtTensor },
        singleInputName: "input_rgb",
        singleOutputName: "logits",
      }),
      createGraphStage({
        name: "wasm-postprocess",
        graph: postGraph,
        pollers: { pred: postPoller },
        defaultInputPort: "logits",
        defaultOutputPort: "pred",
      }),
    ],
    { maxInFlight: 1, dropPolicy: "drop_newest" }
  );

  // Send 2 green-dominant RGBA frames concurrently to also exercise drop_newest backpressure
  const greenPixels = new Uint8Array(2 * 2 * 4);
  for (let i = 0; i < greenPixels.length; i += 4) {
    greenPixels[i] = 20;
    greenPixels[i + 1] = 240;
    greenPixels[i + 2] = 30;
    greenPixels[i + 3] = 255;
  }
  const frame1 = writeRgbaToPacket(greenPixels, 2, 2, 100n);
  const frame2 = writeRgbaToPacket(greenPixels, 2, 2, 200n);

  const [res1, res2] = await Promise.all([pipeline.process(frame1), pipeline.process(frame2)]);
  assert.equal(res1.dropped, false);
  assert.equal(res2.dropped, true);
  assert.equal(pipeline.droppedCount, 1);
  frame2.dispose();

  assert.equal(res1.output.asI64(), 1n);
  assert.equal(res1.output.timestamp, 100n);
  assert.ok(res1.output.getMetadata("score") > 1.5);
  res1.output.dispose();

  const metrics = pipeline.stageMetrics();
  assert.equal(metrics.length, 3);
  assert.equal(metrics[0].calls, 1);
  assert.equal(metrics[1].calls, 1);
  assert.equal(metrics[2].calls, 1);

  prePoller.dispose();
  preGraph.close();
  postPoller.dispose();
  postGraph.close();
});

test("createWebGpuStage uploads directly from WASM linear memory via queue.writeBuffer", async () => {
  await initLmflow();

  let uploadedByteLen = 0;
  let uploadedBytesCopy = null;
  const mockDevice = {
    queue: {
      writeBuffer(_gpuBuf, _offset, dataView) {
        uploadedByteLen = dataView.byteLength;
        uploadedBytesCopy = new Uint8Array(dataView.buffer, dataView.byteOffset, dataView.byteLength).slice();
      },
    },
  };

  const gpuStage = createWebGpuStage({
    name: "gpu-scale",
    device: mockDevice,
    async run(pkt, gpu) {
      const dummyGpuBuffer = { id: "buf0" };
      gpu.uploadPacket(pkt, dummyGpuBuffer, 0);
      const inF32 = new Float32Array(uploadedBytesCopy.buffer);
      const outF32 = inF32.map((v) => v * 3.0);
      return gpu.createPacketFromBuffer([outF32.length], DType.F32, outF32, pkt.timestamp);
    },
  });

  const input = Packet.allocBuffer([3], DType.F32, (v) => v.set([2, 4, 6]), 888n);
  const out = await gpuStage.run(input);
  assert.equal(uploadedByteLen, 12);
  assert.equal(out.timestamp, 888n);
  assert.deepEqual(Array.from(out.viewTypedArray()), [6, 12, 18]);
  out.dispose();
});
