import test from "node:test";
import assert from "node:assert/strict";
import {
  DType,
  LogLevel,
  Packet,
  TypeId,
  abiVersion,
  initLmflow,
  isInitialized,
  preflightYaml,
  registerTypeDescriptor,
  registeredKernels,
  sdkVersion,
  setLogCallback,
  typeId,
  typeName,
} from "../src/index.mjs";

test("initLmflow is idempotent, concurrent-safe, and ships zero built-in business kernels", async () => {
  await Promise.all([initLmflow(), initLmflow(), initLmflow()]);
  assert.equal(isInitialized(), true);
  assert.equal(abiVersion(), 6);
  assert.match(sdkVersion(), /^\d+\.\d+\.\d+/);
  assert.deepEqual(registeredKernels(), []);
});

test("Packet supports all builtin types, shallow clone refCount, timestamps, and typed metadata", async () => {
  await initLmflow();

  const pEmpty = Packet.empty();
  assert.equal(pEmpty.isEmpty, true);
  assert.equal(pEmpty.typeId, TypeId.EMPTY);
  pEmpty.dispose();

  const pI64 = Packet.i64(42n, 1000n);
  assert.equal(pI64.typeId, TypeId.I64);
  assert.equal(pI64.asI64(), 42n);
  assert.equal(pI64.asNumber(), 42);
  assert.equal(pI64.timestamp, 1000n);
  assert.equal(pI64.refCount, 1);

  const pClone = pI64.clone();
  assert.equal(pI64.refCount, 2);
  assert.equal(pClone.refCount, 2);
  pClone.timestamp = 2000n;
  assert.equal(pI64.timestamp, 1000n);
  assert.equal(pClone.timestamp, 2000n);
  pClone.dispose();
  assert.equal(pI64.refCount, 1);

  pI64
    .setMetadata("flag", true)
    .setMetadata("count", 99)
    .setMetadataF64("score", 0.875)
    .setMetadata("label", "cat");

  assert.equal(pI64.hasMetadata("label"), true);
  assert.equal(pI64.getMetadata("flag"), true);
  assert.equal(pI64.getMetadata("count"), 99);
  assert.equal(pI64.getMetadata("score"), 0.875);
  assert.equal(pI64.getMetadata("label"), "cat");
  assert.deepEqual(pI64.metadataKeys().sort(), ["count", "flag", "label", "score"]);
  assert.equal(pI64.removeMetadata("flag"), true);
  assert.equal(pI64.hasMetadata("flag"), false);
  pI64.dispose();

  const pF64 = Packet.f64(3.25, 10);
  assert.equal(pF64.asF64(), 3.25);
  assert.equal(pF64.timestamp, 10n);
  pF64.dispose();

  const pBool = Packet.bool(true);
  assert.equal(pBool.asBool(), true);
  pBool.dispose();

  const pStr = Packet.string("hello-wasm");
  assert.equal(pStr.asString(), "hello-wasm");
  pStr.dispose();

  const pBytes = Packet.bytes(new Uint8Array([1, 2, 3, 4]), 55);
  assert.deepEqual(Array.from(pBytes.copyBytes()), [1, 2, 3, 4]);
  assert.equal(pBytes.byteSize, 4);
  pBytes.dispose();

  const pBuf = Packet.buffer(new Float32Array([1.5, -2.5, 3.0, 4.0]), [2, 2], DType.F32, 77);
  assert.equal(pBuf.typeId, TypeId.BUFFER);
  assert.equal(pBuf.bufferDtype, DType.F32);
  assert.deepEqual(pBuf.bufferShape, [2, 2]);
  assert.deepEqual(pBuf.bufferStrides, [8, 4]);
  assert.deepEqual(Array.from(pBuf.viewTypedArray()), [1.5, -2.5, 3.0, 4.0]);
  pBuf.dispose();
});

test("Custom type descriptor registration, preflightYaml, and log callback", async () => {
  await initLmflow();

  const id = registerTypeDescriptor("custom.web.BBox2D", 16, 4);
  assert.equal(id, typeId("custom.web.BBox2D"));
  assert.equal(typeName(id), "custom.web.BBox2D");

  const summary = preflightYaml(`
input_ports: [in]
output_ports: [out]
nodes:
  - name: router
    type: route
    input_ports: [in]
    output_ports: [out]
    routes:
      - to: out
        default: true
`);
  assert.deepEqual(summary.inputPorts, ["in"]);
  assert.deepEqual(summary.outputPorts, ["out"]);
  assert.equal(summary.nodes.length, 1);
  assert.equal(summary.nodes[0].type, "route");

  assert.throws(() => preflightYaml("not: [valid: yaml"), /YAML/i);

  const logs = [];
  setLogCallback((level, msg) => logs.push({ level, msg }));
  setLogCallback(null);
  assert.ok(Array.isArray(logs));
  assert.equal(LogLevel.INFO, 2);
});
