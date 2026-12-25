import test from "node:test";
import assert from "node:assert/strict";
import {
  DType,
  Graph,
  Packet,
  WasmLinearBuffer,
  getWasmMemory,
  initLmflow,
  registerKernel,
} from "../src/index.mjs";

test("WasmLinearBuffer allocates 8B-aligned zero-copy views and moves into Packet with identical pointer", async () => {
  await initLmflow();

  const mem = getWasmMemory();
  const buf = WasmLinearBuffer.alloc([16, 16, 4], DType.U8);
  const originalPtr = buf.ptr;
  assert.ok(originalPtr > 0);
  assert.equal(originalPtr % 8, 0, "LMFlow BufferData (AlignedBytes) must be 8-byte aligned");
  assert.equal(buf.byteLength, 16 * 16 * 4);

  const u8 = buf.asUint8Array();
  const clamped = buf.asUint8ClampedArray();
  assert.equal(u8.buffer, mem.buffer, "Uint8Array view must point directly into WASM linear memory");
  assert.equal(clamped.buffer, mem.buffer, "Uint8ClampedArray view must point directly into WASM linear memory");
  assert.equal(u8.byteOffset, originalPtr);

  for (let i = 0; i < u8.length; i++) {
    clamped[i] = i & 0xff;
  }

  // Move ownership into Packet with zero copies
  const pkt = buf.intoPacket(1234n);
  assert.equal(pkt.bufferPtr, originalPtr, "intoPacket must preserve exact pointer with zero copies");
  assert.equal(pkt.bufferByteLength, 1024);
  assert.equal(pkt.timestamp, 1234n);

  const readView = pkt.viewClamped();
  assert.equal(readView.buffer, getWasmMemory().buffer);
  assert.equal(readView.byteOffset, originalPtr);
  assert.equal(readView[17], 17);
  assert.equal(readView[255], 255);

  // Accessing moved WasmLinearBuffer throws cleanly
  assert.throws(() => buf.asUint8Array(), /already been moved|disposed/i);
  pkt.dispose();
});

test("Packet.mutateInPlace uses Copy-on-Write: zero-copy when unique, detaches when shared", async () => {
  await initLmflow();

  const pkt = Packet.allocBuffer([4], DType.F32, (f32) => {
    f32.set([1.0, 2.0, 3.0, 4.0]);
  });
  const ptrUnique = pkt.bufferPtr;
  assert.equal(pkt.refCount, 1);

  // Unique owner -> in-place zero-copy mutation keeps exact same WASM pointer
  pkt.mutateInPlace((view, info) => {
    assert.equal(info.ptr, ptrUnique);
    for (let i = 0; i < view.length; i++) view[i] *= 10;
  });
  assert.equal(pkt.bufferPtr, ptrUnique);
  assert.deepEqual(Array.from(pkt.viewTypedArray()), [10, 20, 30, 40]);

  // Shared clone -> CoW allocates detached copy, leaving original clone untouched
  const shared = pkt.clone();
  assert.equal(pkt.refCount, 2);
  pkt.mutateInPlace((view) => {
    view[0] = 999;
  });
  assert.notEqual(pkt.bufferPtr, ptrUnique, "Shared mutation must CoW-detach to a new pointer");
  assert.equal(shared.bufferPtr, ptrUnique, "Original clone must retain original pointer");
  assert.deepEqual(Array.from(shared.viewTypedArray()), [10, 20, 30, 40]);
  assert.deepEqual(Array.from(pkt.viewTypedArray()), [999, 20, 30, 40]);

  shared.dispose();
  pkt.dispose();
});

test("Graph in-place zero-copy pipeline via takeInput + mutateInPlace + emitTake", async () => {
  await initLmflow();

  let observedPtrInKernel1 = 0;
  let observedPtrInKernel2 = 0;

  registerKernel("InPlaceAddOne", (ctx) => {
    const pkt = ctx.takeInput(0);
    pkt.mutateInPlace((f32, info) => {
      observedPtrInKernel1 = info.ptr;
      for (let i = 0; i < f32.length; i++) f32[i] += 1.0;
    });
    ctx.emitTake(0, pkt);
    pkt.dispose();
  });

  registerKernel("InPlaceDouble", (ctx) => {
    const pkt = ctx.takeInput(0);
    pkt.mutateInPlace((f32, info) => {
      observedPtrInKernel2 = info.ptr;
      for (let i = 0; i < f32.length; i++) f32[i] *= 2.0;
    });
    ctx.emitTake(0, pkt);
    pkt.dispose();
  });

  const graph = Graph.fromYaml(`
input_ports: [x]
output_ports: [y]
nodes:
  - name: add1
    kernel: InPlaceAddOne
    input_ports: [x]
    output_ports: [mid]
  - name: mul2
    kernel: InPlaceDouble
    input_ports: [mid]
    output_ports: [y]
`);
  const poller = graph.addPoller("y");
  graph.start();

  const inputPkt = Packet.allocBuffer([4], DType.F32, (v) => v.set([1, 2, 3, 4]), 42);
  const inputPtr = inputPkt.bufferPtr;
  graph.sendTake("x", inputPkt);
  inputPkt.dispose();

  graph.pumpAll();
  const out = poller.tryNext();
  assert.ok(out);
  assert.equal(observedPtrInKernel1, inputPtr, "Kernel 1 must mutate original buffer in-place");
  assert.equal(observedPtrInKernel2, inputPtr, "Kernel 2 must mutate same buffer in-place");
  assert.equal(out.bufferPtr, inputPtr, "Output packet must still point to original zero-copy buffer");
  assert.deepEqual(Array.from(out.viewTypedArray()), [4, 6, 8, 10]);

  out.dispose();
  poller.dispose();
  graph.close();
});
