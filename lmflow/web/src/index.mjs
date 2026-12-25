import {
  DType,
  DTYPE_BYTE_SIZE,
  DTYPE_NAME,
  LogLevel,
  State,
  StatusCode,
  TerminationKind,
  Timestamp,
  TypeId,
  inferDTypeFromTypedArray,
  toBigIntTimestamp,
  typedArrayCtorForDType,
} from "./constants.mjs";
import { getWasm, getWasmMemory, initLmflow, isInitialized } from "./wasm_loader.mjs";
import {
  WasmLinearBuffer,
  viewPacketBytes,
  viewPacketClamped,
  viewPacketTypedArray,
  withMutablePacketView,
} from "./zero_copy.mjs";

export {
  DType,
  DTYPE_BYTE_SIZE,
  DTYPE_NAME,
  LogLevel,
  State,
  StatusCode,
  TerminationKind,
  Timestamp,
  TypeId,
  WasmLinearBuffer,
  getWasmMemory,
  inferDTypeFromTypedArray,
  initLmflow,
  isInitialized,
  typedArrayCtorForDType,
  viewPacketBytes,
  viewPacketClamped,
  viewPacketTypedArray,
  withMutablePacketView,
};

/**
 * Attach `intoPacket(ts?)` to `WasmLinearBuffer` so callers get a high-level `Packet`.
 */
WasmLinearBuffer.prototype.intoPacket = function intoPacket(timestamp) {
  return Packet._fromRaw(this.intoRawPacket(timestamp));
};

export function abiVersion() {
  return getWasm().abi_version();
}

export function sdkVersion() {
  return getWasm().sdk_version();
}

export function registeredKernels() {
  return Array.from(getWasm().registered_kernels());
}

export function typeId(stableName) {
  return getWasm().type_id(stableName);
}

export function typeName(id) {
  return getWasm().type_name(typeof id === "bigint" ? id : BigInt(id));
}

export function registerTypeDescriptor(stableName, size, align) {
  return getWasm().register_type_descriptor(stableName, size, align);
}

export function setLogCallback(callback) {
  getWasm().set_log_callback(callback ?? undefined);
}

export function preflightYaml(yaml) {
  return JSON.parse(getWasm().preflight_yaml(yaml));
}

function parseMetadataJson(rawJson) {
  if (rawJson === undefined || rawJson === null) return undefined;
  const parsed = JSON.parse(rawJson);
  if (parsed.type === "int") {
    const big = BigInt(parsed.value);
    const num = Number(big);
    return Number.isSafeInteger(num) ? num : big;
  }
  return parsed.value;
}

/**
 * Immutable-by-default reference-counted LMFlow Packet handle.
 *
 * Supports cheap shallow `clone()`, zero-copy WASM linear-memory views (`viewBytes()`,
 * `viewClamped()`, `viewTypedArray()`), Copy-on-Write in-place mutation (`mutateInPlace()`),
 * typed metadata, and deterministic `dispose()` / `Symbol.dispose`.
 */
export class Packet {
  #raw;

  constructor(raw) {
    this.#raw = raw;
  }

  static _fromRaw(raw) {
    return new Packet(raw);
  }

  _rawHandle() {
    if (!this.#raw) {
      throw new Error("Packet has already been disposed");
    }
    return this.#raw;
  }

  static empty() {
    return new Packet(getWasm().WasmPacket.empty());
  }

  static i64(value, timestamp) {
    const v = typeof value === "bigint" ? value : BigInt(Math.trunc(value));
    return new Packet(getWasm().WasmPacket.from_i64(v, toBigIntTimestamp(timestamp)));
  }

  static f64(value, timestamp) {
    return new Packet(getWasm().WasmPacket.from_f64(Number(value), toBigIntTimestamp(timestamp)));
  }

  static bool(value, timestamp) {
    return new Packet(getWasm().WasmPacket.from_bool(Boolean(value), toBigIntTimestamp(timestamp)));
  }

  static string(value, timestamp) {
    return new Packet(getWasm().WasmPacket.from_string(String(value), toBigIntTimestamp(timestamp)));
  }

  static bytes(data, timestamp) {
    const view =
      data instanceof Uint8Array
        ? data
        : ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
          : data instanceof ArrayBuffer
            ? new Uint8Array(data)
            : Uint8Array.from(data);
    return new Packet(getWasm().WasmPacket.from_bytes(view, toBigIntTimestamp(timestamp)));
  }

  /**
   * Create a contiguous N-dimensional BUFFER packet by copying `data` into aligned WASM memory.
   * For zero-copy staging, use `Packet.allocBuffer(shape, dtype, writer, ts)` or `WasmLinearBuffer`.
   */
  static buffer(data, shape, dtype, timestamp) {
    const resolvedDtype = dtype ?? inferDTypeFromTypedArray(data);
    const bytes =
      data instanceof Uint8Array
        ? data
        : ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
          : data instanceof ArrayBuffer
            ? new Uint8Array(data)
            : new Uint8Array(data);
    const resolvedShape = shape ?? [bytes.byteLength / (DTYPE_BYTE_SIZE[resolvedDtype] ?? 1)];
    return new Packet(
      getWasm().WasmPacket.from_buffer_copy(
        Int32Array.from(resolvedShape),
        resolvedDtype,
        bytes,
        toBigIntTimestamp(timestamp)
      )
    );
  }

  /**
   * Allocate an 8-byte-aligned buffer directly in WASM linear memory, let `writer` fill it
   * in-place, and move ownership into a Packet with zero memory copies.
   */
  static allocBuffer(shape, dtype = DType.U8, writer, timestamp) {
    const buf = WasmLinearBuffer.alloc(shape, dtype);
    try {
      if (typeof writer === "function") {
        writer(buf.asTypedArray(), buf);
      }
      return buf.intoPacket(timestamp);
    } catch (err) {
      buf.dispose();
      throw err;
    }
  }

  static fromLinearBuffer(linearBuffer, timestamp) {
    return linearBuffer.intoPacket(timestamp);
  }

  clone() {
    return new Packet(this._rawHandle().clone_packet());
  }

  get isConsumed() {
    return !this.#raw || this.#raw.is_consumed();
  }

  get isEmpty() {
    return this._rawHandle().is_empty();
  }

  get typeId() {
    return this._rawHandle().type_id();
  }

  get typeName() {
    return this._rawHandle().type_name();
  }

  get timestamp() {
    return this._rawHandle().timestamp();
  }

  set timestamp(ts) {
    this._rawHandle().set_timestamp(toBigIntTimestamp(ts));
  }

  withTimestamp(ts) {
    this.timestamp = ts;
    return this;
  }

  get byteSize() {
    return this._rawHandle().byte_size();
  }

  get refCount() {
    return this._rawHandle().ref_count();
  }

  asI64() {
    return this._rawHandle().as_i64();
  }

  asNumber() {
    const f = this.asF64();
    if (f !== undefined) return f;
    const i = this.asI64();
    if (i !== undefined) return Number(i);
    return undefined;
  }

  asF64() {
    return this._rawHandle().as_f64();
  }

  asBool() {
    return this._rawHandle().as_bool();
  }

  asString() {
    return this._rawHandle().as_string();
  }

  copyBytes() {
    return this._rawHandle().copy_bytes();
  }

  get bufferPtr() {
    return this._rawHandle().buffer_ptr();
  }

  get bufferByteLength() {
    return this._rawHandle().buffer_len();
  }

  get bufferDtype() {
    return this._rawHandle().buffer_dtype();
  }

  get bufferShape() {
    return Array.from(this._rawHandle().buffer_shape());
  }

  get bufferStrides() {
    return Array.from(this._rawHandle().buffer_strides());
  }

  /** Zero-copy Uint8Array view over WASM linear memory (do not mutate directly). */
  viewBytes() {
    return viewPacketBytes(this);
  }

  /** Zero-copy Uint8ClampedArray view over WASM linear memory (ideal for RGBA images). */
  viewClamped() {
    return viewPacketClamped(this);
  }

  /** Zero-copy TypedArray matching bufferDtype directly over WASM linear memory. */
  viewTypedArray() {
    return viewPacketTypedArray(this);
  }

  /** Copy-on-Write in-place zero-copy mutation inside WASM linear memory. */
  mutateInPlace(fn) {
    return withMutablePacketView(this, fn);
  }

  setMetadata(key, value) {
    const raw = this._rawHandle();
    if (typeof value === "boolean") {
      raw.set_metadata_bool(key, value);
    } else if (typeof value === "bigint") {
      raw.set_metadata_i64(key, value);
    } else if (typeof value === "number") {
      if (Number.isInteger(value) && Number.isSafeInteger(value)) {
        raw.set_metadata_i64(key, BigInt(value));
      } else {
        raw.set_metadata_f64(key, value);
      }
    } else if (typeof value === "string") {
      raw.set_metadata_string(key, value);
    } else {
      throw new TypeError(`Unsupported metadata value type for key "${key}": ${typeof value}`);
    }
    return this;
  }

  setMetadataI64(key, value) {
    this._rawHandle().set_metadata_i64(key, typeof value === "bigint" ? value : BigInt(Math.trunc(value)));
    return this;
  }

  setMetadataF64(key, value) {
    this._rawHandle().set_metadata_f64(key, Number(value));
    return this;
  }

  hasMetadata(key) {
    return this._rawHandle().has_metadata(key);
  }

  removeMetadata(key) {
    return this._rawHandle().remove_metadata(key);
  }

  metadataKeys() {
    return Array.from(this._rawHandle().metadata_keys());
  }

  getMetadata(key) {
    return parseMetadataJson(this._rawHandle().metadata_json(key));
  }

  metadataObject() {
    const out = {};
    for (const k of this.metadataKeys()) {
      out[k] = this.getMetadata(k);
    }
    return out;
  }

  dispose() {
    if (this.#raw) {
      this.#raw.free();
      this.#raw = null;
    }
  }

  [Symbol.dispose]() {
    this.dispose();
  }
}

function resolvePortIndex(port, lookupByName, lookupByTag, kind) {
  if (typeof port === "number") return port;
  if (typeof port === "string") {
    const byName = lookupByName(port);
    if (byName !== undefined) return byName;
    const colon = port.indexOf(":");
    const tag = colon >= 0 ? port.slice(0, colon) : port;
    const tagIdx = colon >= 0 ? Number(port.slice(colon + 1)) : 0;
    const byTag = lookupByTag(tag, Number.isFinite(tagIdx) ? tagIdx : 0);
    if (byTag !== undefined) return byTag;
    throw new RangeError(`Unknown ${kind} port "${port}"`);
  }
  throw new TypeError(`Expected port index or port name/tag, got ${typeof port}`);
}

function resolveTypeId(typeSpec) {
  if (typeof typeSpec === "bigint") return typeSpec;
  if (typeof typeSpec === "number") return BigInt(typeSpec);
  if (typeof typeSpec === "string") {
    const upper = typeSpec.toUpperCase();
    if (upper in TypeId) return TypeId[upper];
    return typeId(typeSpec);
  }
  throw new TypeError(`Invalid type specification: ${typeSpec}`);
}

/**
 * Callback-scoped contract builder passed to a kernel's `getContract(contract)`.
 */
export class Contract {
  #raw;

  constructor(raw) {
    this.#raw = raw;
  }

  get numInputs() {
    return this.#raw.num_inputs();
  }

  get numOutputs() {
    return this.#raw.num_outputs();
  }

  inputIndex(name) {
    return this.#raw.input_index(name);
  }

  outputIndex(name) {
    return this.#raw.output_index(name);
  }

  inputId(tag, index = 0) {
    return this.#raw.input_id(tag, index);
  }

  outputId(tag, index = 0) {
    return this.#raw.output_id(tag, index);
  }

  inputName(idx) {
    return this.#raw.input_name(idx);
  }

  outputName(idx) {
    return this.#raw.output_name(idx);
  }

  #inIdx(port) {
    return resolvePortIndex(
      port,
      (n) => this.#raw.input_index(n),
      (t, i) => this.#raw.input_id(t, i),
      "input"
    );
  }

  #outIdx(port) {
    return resolvePortIndex(
      port,
      (n) => this.#raw.output_index(n),
      (t, i) => this.#raw.output_id(t, i),
      "output"
    );
  }

  setInputAny(port) {
    this.#raw.input_set_any(this.#inIdx(port));
    return this;
  }

  setOutputAny(port) {
    this.#raw.output_set_any(this.#outIdx(port));
    return this;
  }

  setInputType(port, typeSpec) {
    this.#raw.input_set_type(this.#inIdx(port), resolveTypeId(typeSpec));
    return this;
  }

  setOutputType(port, typeSpec) {
    this.#raw.output_set_type(this.#outIdx(port), resolveTypeId(typeSpec));
    return this;
  }

  requireSidePacket(name) {
    this.#raw.require_side_packet(name);
    return this;
  }

  setError(message) {
    this.#raw.set_error(String(message));
    return this;
  }
}

/**
 * Callback-scoped execution context passed to JS kernel lifecycle and process methods.
 */
export class Context {
  #raw;

  constructor(raw) {
    this.#raw = raw;
  }

  get nodeName() {
    return this.#raw.node_name();
  }

  get kernelName() {
    return this.#raw.kernel_name();
  }

  get numInputs() {
    return this.#raw.num_inputs();
  }

  get numOutputs() {
    return this.#raw.num_outputs();
  }

  get timestamp() {
    return this.#raw.input_timestamp();
  }

  get terminationKind() {
    return this.#raw.termination_kind();
  }

  inputIndex(name) {
    return this.#raw.input_index(name);
  }

  outputIndex(name) {
    return this.#raw.output_index(name);
  }

  inputId(tag, index = 0) {
    return this.#raw.input_id(tag, index);
  }

  outputId(tag, index = 0) {
    return this.#raw.output_id(tag, index);
  }

  inputName(idx) {
    return this.#raw.input_name(idx);
  }

  outputName(idx) {
    return this.#raw.output_name(idx);
  }

  #inIdx(port) {
    return resolvePortIndex(
      port,
      (n) => this.#raw.input_index(n),
      (t, i) => this.#raw.input_id(t, i),
      "input"
    );
  }

  #outIdx(port) {
    return resolvePortIndex(
      port,
      (n) => this.#raw.output_index(n),
      (t, i) => this.#raw.output_id(t, i),
      "output"
    );
  }

  inputIsEmpty(port) {
    return this.#raw.input_is_empty(this.#inIdx(port));
  }

  inputIsDone(port) {
    return this.#raw.input_is_done(this.#inIdx(port));
  }

  inputCount(port) {
    return this.#raw.input_count(this.#inIdx(port));
  }

  input(port) {
    const raw = this.#raw.input(this.#inIdx(port));
    return raw ? Packet._fromRaw(raw) : null;
  }

  inputAt(port, k) {
    const raw = this.#raw.input_at(this.#inIdx(port), k);
    return raw ? Packet._fromRaw(raw) : null;
  }

  /** Take ownership of input packet so `mutateInPlace()` can operate with zero copies. */
  takeInput(port) {
    return Packet._fromRaw(this.#raw.take_input(this.#inIdx(port)));
  }

  takeInputAt(port, k) {
    return Packet._fromRaw(this.#raw.take_input_at(this.#inIdx(port), k));
  }

  emit(port, packet) {
    this.#raw.emit(this.#outIdx(port), packet._rawHandle());
  }

  /** Move ownership of `packet` into the output port (preserves refCount == 1 for downstream CoW). */
  emitTake(port, packet) {
    this.#raw.emit_take(this.#outIdx(port), packet._rawHandle());
  }

  forward(inPort, outPort) {
    this.#raw.forward(this.#inIdx(inPort), this.#outIdx(outPort));
  }

  forwardAt(inPort, k, outPort) {
    this.#raw.forward_at(this.#inIdx(inPort), k, this.#outIdx(outPort));
  }

  setNextTimestampBound(port, bound) {
    this.#raw.set_next_timestamp_bound(this.#outIdx(port), toBigIntTimestamp(bound));
  }

  hasOption(key) {
    return this.#raw.has_option(key);
  }

  optionI64(key, defaultValue = 0n) {
    const d = typeof defaultValue === "bigint" ? defaultValue : BigInt(Math.trunc(defaultValue));
    return this.#raw.option_i64(key, d);
  }

  optionF64(key, defaultValue = 0) {
    return this.#raw.option_f64(key, Number(defaultValue));
  }

  optionBool(key, defaultValue = false) {
    return this.#raw.option_bool(key, Boolean(defaultValue));
  }

  optionStr(key, defaultValue = "") {
    return this.#raw.option_str(key, String(defaultValue));
  }

  options() {
    return JSON.parse(this.#raw.options_json());
  }

  option(key, defaultValue) {
    const all = this.options();
    if (all && typeof all === "object" && Object.prototype.hasOwnProperty.call(all, key)) {
      return all[key];
    }
    return defaultValue;
  }

  hasSidePacket(name) {
    return this.#raw.has_side_packet(name);
  }

  sidePacket(name) {
    const raw = this.#raw.side_packet(name);
    return raw ? Packet._fromRaw(raw) : null;
  }

  log(level, message) {
    this.#raw.log(level, String(message));
  }

  setError(message) {
    this.#raw.set_error(String(message));
  }

  counterAdd(name, delta = 1) {
    this.#raw.counter_add(name, typeof delta === "bigint" ? delta : BigInt(Math.trunc(delta)));
  }
}

function wrapKernelInstance(rawInst) {
  const wrapped = {
    process(rawCtx) {
      return rawInst.process(new Context(rawCtx));
    },
  };
  if (typeof rawInst.initialize === "function") {
    wrapped.initialize = (rawCtx) => rawInst.initialize(new Context(rawCtx));
  }
  if (typeof rawInst.beginRun === "function") {
    wrapped.beginRun = (rawCtx) => rawInst.beginRun(new Context(rawCtx));
  }
  if (typeof rawInst.endRun === "function") {
    wrapped.endRun = (rawCtx, kind, err) => rawInst.endRun(new Context(rawCtx), kind, err);
  }
  if (typeof rawInst.shutdown === "function") {
    wrapped.shutdown = (rawCtx) => rawInst.shutdown(new Context(rawCtx));
  }
  return wrapped;
}

/**
 * Register (or hot-replace) a custom JavaScript kernel in LMFlow's registry.
 *
 * Accepts:
 * - A function `(ctx: Context) => void` (stateless kernel)
 * - A class constructor implementing `process(ctx)` (plus optional static `getContract(contract)`)
 * - A spec object `{ create: () => KernelInstance, getContract?: (contract) => void }`
 * - A plain template object `{ process(ctx), initialize?(ctx), beginRun?(ctx), endRun?(ctx), shutdown?(ctx), getContract?(contract) }`
 */
export function registerKernel(name, spec) {
  const wasm = getWasm();
  let createFn;
  let getContractFn;

  if (typeof spec === "function") {
    if (spec.prototype && typeof spec.prototype.process === "function") {
      createFn = () => wrapKernelInstance(new spec());
      if (typeof spec.getContract === "function") {
        getContractFn = (rawContract) => spec.getContract(new Contract(rawContract));
      }
    } else {
      createFn = () => wrapKernelInstance({ process: spec });
    }
  } else if (spec && typeof spec === "object") {
    if (typeof spec.create === "function") {
      createFn = () => wrapKernelInstance(spec.create());
    } else if (typeof spec.process === "function") {
      createFn = () => wrapKernelInstance({ ...spec });
    } else {
      throw new TypeError(`Kernel spec for "${name}" must provide create() or process(ctx)`);
    }
    if (typeof spec.getContract === "function") {
      getContractFn = (rawContract) => spec.getContract(new Contract(rawContract));
    }
  } else {
    throw new TypeError(`Unsupported kernel specification for "${name}"`);
  }

  wasm.register_js_kernel(name, createFn, getContractFn);
}

export class Input {
  #raw;

  constructor(raw) {
    this.#raw = raw;
  }

  send(packet) {
    this.#raw.send(packet._rawHandle());
  }

  sendTake(packet) {
    this.#raw.send_take(packet._rawHandle());
  }

  trySend(packet) {
    return this.#raw.try_send(packet._rawHandle());
  }

  trySendTake(packet) {
    return this.#raw.try_send_take(packet._rawHandle());
  }

  close() {
    this.#raw.close();
  }

  dispose() {
    if (this.#raw) {
      this.#raw.free();
      this.#raw = null;
    }
  }

  [Symbol.dispose]() {
    this.dispose();
  }
}

export class Poller {
  #raw;

  constructor(raw) {
    this.#raw = raw;
  }

  tryNext() {
    const raw = this.#raw.try_next();
    return raw ? Packet._fromRaw(raw) : null;
  }

  tryNextStatus() {
    const res = this.#raw.try_next_status();
    if (res.status === "packet") {
      return { status: "packet", packet: Packet._fromRaw(res.packet) };
    }
    return res;
  }

  tryNextEvent() {
    const ev = this.#raw.try_next_event();
    if (!ev) return null;
    if (ev.kind === "packet") {
      return { kind: "packet", timestamp: ev.timestamp, packet: Packet._fromRaw(ev.packet) };
    }
    return ev;
  }

  drain() {
    const out = [];
    while (true) {
      const pkt = this.tryNext();
      if (!pkt) break;
      out.push(pkt);
    }
    return out;
  }

  get isClosed() {
    return this.#raw.is_closed();
  }

  get isEmpty() {
    return this.#raw.is_empty();
  }

  close() {
    if (this.#raw) {
      this.#raw.close();
    }
  }

  dispose() {
    if (this.#raw) {
      this.#raw.close();
      this.#raw.free();
      this.#raw = null;
    }
  }

  [Symbol.dispose]() {
    this.dispose();
  }
}

export class Graph {
  #raw;

  constructor(raw) {
    this.#raw = raw;
  }

  /**
   * Build a Graph from YAML configuration.
   *
   * @param {string} yaml
   * @param {object} [options]
   * @param {boolean} [options.autoDelegating=true]
   *   When true, nodes without an explicit `executor:` are automatically bound to a
   *   zero-thread `DelegatingExecutor` so desktop YAML graphs work unchanged in WASM.
   */
  static fromYaml(yaml, options = {}) {
    const autoDelegating = options.autoDelegating ?? true;
    return new Graph(getWasm().WasmGraph.from_yaml(yaml, autoDelegating));
  }

  #requireRaw() {
    if (!this.#raw) {
      throw new Error("Graph has already been disposed");
    }
    return this.#raw;
  }

  input(port) {
    return new Input(this.#requireRaw().input(port));
  }

  addPoller(port, options = {}) {
    if (options.capacity !== undefined || options.overflow !== undefined) {
      const capacity = options.capacity ?? 64;
      const overflow = options.overflow ?? "drop_oldest";
      return new Poller(this.#requireRaw().add_poller_with_options(port, capacity, overflow));
    }
    return new Poller(
      this.#requireRaw().add_poller(port, Boolean(options.observeTimestampBounds))
    );
  }

  observe(port, callback, options = {}) {
    this.#requireRaw().observe(
      port,
      (rawPkt) => callback(Packet._fromRaw(rawPkt)),
      Boolean(options.observeTimestampBounds)
    );
  }

  setSidePacket(name, packet) {
    this.#requireRaw().set_side_packet(name, packet._rawHandle());
  }

  start() {
    this.#requireRaw().start();
  }

  reset() {
    this.#requireRaw().reset();
  }

  pause() {
    this.#requireRaw().pause();
  }

  resume() {
    this.#requireRaw().resume();
  }

  get isPaused() {
    return this.#requireRaw().is_paused();
  }

  get isIdle() {
    return this.#requireRaw().is_idle();
  }

  cancel() {
    this.#requireRaw().cancel();
  }

  send(port, packet) {
    this.#requireRaw().send(port, packet._rawHandle());
  }

  sendTake(port, packet) {
    this.#requireRaw().send_take(port, packet._rawHandle());
  }

  trySend(port, packet) {
    return this.#requireRaw().try_send(port, packet._rawHandle());
  }

  closeInput(port) {
    this.#requireRaw().close_input(port);
  }

  closeAllInputs() {
    this.#requireRaw().close_all_inputs();
  }

  pumpStep() {
    return this.#requireRaw().pump_step();
  }

  pumpSteps(maxSteps) {
    return this.#requireRaw().pump_steps(maxSteps);
  }

  pumpAll(maxSteps = 0) {
    return this.#requireRaw().pump_all(maxSteps);
  }

  /**
   * Convenience helper for single-request / per-frame graphs:
   * sends `packet` to `inputPort`, pumps until quiescent, and drains `poller`.
   */
  runFrame(inputPort, packet, poller, options = {}) {
    if (options.take) {
      this.sendTake(inputPort, packet);
    } else {
      this.send(inputPort, packet);
    }
    const steps = this.pumpAll(options.maxSteps ?? 0);
    const outputs = poller ? poller.drain() : [];
    return { steps, outputs };
  }

  close() {
    if (this.#raw) {
      this.#raw.close();
      this.#raw.free();
      this.#raw = null;
    }
  }

  dispose() {
    this.close();
  }

  [Symbol.dispose]() {
    this.close();
  }

  get state() {
    return this.#raw ? this.#raw.state() : State.TERMINATED;
  }

  get stateName() {
    return this.#raw ? this.#raw.state_name() : "terminated";
  }

  get lastError() {
    return this.#requireRaw().last_error() ?? null;
  }

  get nodeCount() {
    return this.#requireRaw().node_count();
  }

  nodeName(index) {
    return this.#requireRaw().node_name(index) ?? null;
  }

  get nodeNames() {
    const count = this.nodeCount;
    const names = [];
    for (let i = 0; i < count; i++) {
      names.push(this.nodeName(i));
    }
    return names;
  }

  nodeInputPortCount(index) {
    return this.#requireRaw().node_input_port_count(index);
  }

  get inputPortNames() {
    return Array.from(this.#requireRaw().input_port_names());
  }

  get outputPortNames() {
    return Array.from(this.#requireRaw().output_port_names());
  }

  get executorNames() {
    return Array.from(this.#requireRaw().executor_names());
  }

  queueDepth(port) {
    return this.#requireRaw().queue_depth(port) ?? null;
  }

  get totalQueued() {
    return this.#requireRaw().total_queued();
  }

  get totalQueuedBytes() {
    return this.#requireRaw().total_queued_bytes();
  }

  droppedCount(port) {
    return this.#requireRaw().dropped_count(port) ?? null;
  }

  counterValue(name) {
    return this.#requireRaw().counter_value(name);
  }

  counterNames() {
    return Array.from(this.#requireRaw().counter_names());
  }

  nodeStats(index) {
    const json = this.#requireRaw().node_stats_json(index);
    return json ? JSON.parse(json) : null;
  }

  allNodeStats() {
    return JSON.parse(this.#requireRaw().all_node_stats_json());
  }

  inputQueueStats(nodeIndex, portIndex) {
    const json = this.#requireRaw().input_queue_stats_json(nodeIndex, portIndex);
    return json ? JSON.parse(json) : null;
  }

  toDot(view = "diagnostics") {
    return this.#requireRaw().to_dot(view);
  }

  toChromeTrace() {
    return this.#requireRaw().to_chrome_trace();
  }

  dump() {
    return this.#requireRaw().dump();
  }
}

/**
 * Single-kernel unit-test harness mirroring `lmflow::KernelRunner` and Python `KernelRunner`.
 */
export class KernelRunner {
  #raw;

  constructor(kernelName, inputPorts = 1, outputPorts = 1) {
    this.#raw = new (getWasm().WasmKernelRunner)(kernelName, inputPorts, outputPorts);
  }

  setOptions(optionsObj) {
    this.#raw.set_options_json(
      typeof optionsObj === "string" ? optionsObj : JSON.stringify(optionsObj)
    );
    return this;
  }

  setSidePacket(name, packet) {
    this.#raw.set_side_packet(name, packet._rawHandle());
    return this;
  }

  initialize() {
    this.#raw.initialize();
    return this;
  }

  beginRun() {
    this.#raw.begin_run();
    return this;
  }

  addInput(port, packet) {
    this.#raw.add_input(port, packet._rawHandle());
    return this;
  }

  addInputTake(port, packet) {
    this.#raw.add_input_take(port, packet._rawHandle());
    return this;
  }

  process(timestamp = 0n) {
    this.#raw.process(toBigIntTimestamp(timestamp));
    return this;
  }

  tryOutput(port = 0) {
    const raw = this.#raw.try_output(port);
    return raw ? Packet._fromRaw(raw) : null;
  }

  endRun(kind = TerminationKind.NORMAL, errorMessage) {
    this.#raw.end_run(kind, errorMessage);
    return this;
  }

  shutdown() {
    return JSON.parse(this.#raw.shutdown());
  }

  cleanupReport() {
    return JSON.parse(this.#raw.cleanup_report_json());
  }

  termination() {
    const raw = this.#raw.termination_json();
    return raw ? JSON.parse(raw) : null;
  }

  dispose() {
    if (this.#raw) {
      this.#raw.free();
      this.#raw = null;
    }
  }

  [Symbol.dispose]() {
    this.dispose();
  }
}
