import {
  DType,
  DTYPE_BYTE_SIZE,
  toBigIntTimestamp,
  typedArrayCtorForDType,
} from "./constants.mjs";
import { getWasm, getWasmMemory } from "./wasm_loader.mjs";

function assertLinearRange(ptr, byteLen, label) {
  if (!ptr || byteLen < 0) {
    throw new Error(`${label} does not have an accessible WASM linear-memory payload`);
  }
  const buf = getWasmMemory().buffer;
  if (ptr + byteLen > buf.byteLength) {
    throw new RangeError(
      `${label} linear-memory range [${ptr}, ${ptr + byteLen}) exceeds WASM memory size ${buf.byteLength}`
    );
  }
  return buf;
}

function buildTypedView(ptr, byteLen, dtype, label) {
  const buf = assertLinearRange(ptr, byteLen, label);
  const Ctor = typedArrayCtorForDType(dtype);
  const bpe = Ctor.BYTES_PER_ELEMENT;
  if (ptr % bpe !== 0 || byteLen % bpe !== 0) {
    return new Uint8Array(buf, ptr, byteLen);
  }
  return new Ctor(buf, ptr, byteLen / bpe);
}

/**
 * Zero-copy staging buffer allocated inside LMFlow's 8-byte-aligned WASM linear memory.
 *
 * Typical workflow:
 * ```js
 * const buf = WasmLinearBuffer.alloc([height, width, 4], DType.U8);
 * buf.asUint8ClampedArray().set(pixels);
 * const pkt = buf.intoPacket(ts); // zero copies — transfers ownership directly into Packet
 * ```
 */
export class WasmLinearBuffer {
  #raw;
  #shape;
  #dtype;

  constructor(raw, shape, dtype) {
    this.#raw = raw;
    this.#shape = shape;
    this.#dtype = dtype;
  }

  /**
   * Allocate an 8-byte-aligned N-D buffer directly in WASM linear memory.
   * @param {number[]} shape
   * @param {number} [dtype=DType.U8]
   */
  static alloc(shape, dtype = DType.U8) {
    const wasm = getWasm();
    const shapeArr = Int32Array.from(shape);
    const raw = wasm.WasmBuffer.alloc(shapeArr, dtype);
    return new WasmLinearBuffer(raw, Array.from(shapeArr), dtype);
  }

  #requireRaw() {
    if (!this.#raw) {
      throw new Error("WasmLinearBuffer has already been moved into a Packet or disposed");
    }
    return this.#raw;
  }

  get ptr() {
    return this.#requireRaw().ptr();
  }

  get byteLength() {
    return this.#requireRaw().byte_len();
  }

  get dtype() {
    return this.#dtype;
  }

  get shape() {
    return [...this.#shape];
  }

  get elementCount() {
    const elemBytes = DTYPE_BYTE_SIZE[this.#dtype] ?? 1;
    return this.byteLength / elemBytes;
  }

  /** Zero-copy Uint8Array view directly over WASM linear memory. */
  asUint8Array() {
    const raw = this.#requireRaw();
    const ptr = raw.ptr();
    const len = raw.byte_len();
    return new Uint8Array(assertLinearRange(ptr, len, "WasmLinearBuffer"), ptr, len);
  }

  /** Zero-copy Uint8ClampedArray view directly over WASM linear memory (ideal for RGBA Canvas/ImageData). */
  asUint8ClampedArray() {
    const raw = this.#requireRaw();
    const ptr = raw.ptr();
    const len = raw.byte_len();
    return new Uint8ClampedArray(assertLinearRange(ptr, len, "WasmLinearBuffer"), ptr, len);
  }

  /** Zero-copy Float32Array view (for F32 tensors / ORT / WebGPU staging). */
  asFloat32Array() {
    const raw = this.#requireRaw();
    const ptr = raw.ptr();
    const len = raw.byte_len();
    if (ptr % 4 !== 0 || len % 4 !== 0) {
      throw new RangeError("Buffer pointer/length is not 4-byte aligned for Float32Array");
    }
    return new Float32Array(assertLinearRange(ptr, len, "WasmLinearBuffer"), ptr, len / 4);
  }

  /** Zero-copy TypedArray matching this buffer's DType. */
  asTypedArray() {
    const raw = this.#requireRaw();
    return buildTypedView(raw.ptr(), raw.byte_len(), this.#dtype, "WasmLinearBuffer");
  }

  /** Copy bytes from any ArrayBufferView into this linear-memory buffer. */
  writeFrom(source) {
    const bytes =
      source instanceof Uint8Array
        ? source
        : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
    const dst = this.asUint8Array();
    if (bytes.byteLength !== dst.byteLength) {
      throw new RangeError(
        `Source byte length ${bytes.byteLength} does not match buffer byteLength ${dst.byteLength}`
      );
    }
    dst.set(bytes);
    return this;
  }

  /**
   * Move ownership of this buffer into a raw `WasmPacket` (zero copies).
   * Prefer `Packet.fromLinearBuffer(buf, ts)` or `buf.intoPacket(ts)` from the main SDK.
   */
  intoRawPacket(timestamp) {
    const raw = this.#requireRaw();
    const pkt = raw.into_packet(toBigIntTimestamp(timestamp));
    raw.free();
    this.#raw = null;
    return pkt;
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

function unwrapRawPacket(packetOrRaw) {
  if (!packetOrRaw) {
    throw new TypeError("Expected a Packet instance");
  }
  return typeof packetOrRaw._rawHandle === "function" ? packetOrRaw._rawHandle() : packetOrRaw;
}

/**
 * Create a zero-copy read-only `Uint8Array` view directly into a BYTES or BUFFER packet's
 * WASM linear memory.
 *
 * Warning: Do not mutate this view directly (use `withMutablePacketView` for CoW-safe
 * in-place mutation) and do not keep the view alive past packet disposal or WASM memory growth.
 */
export function viewPacketBytes(packet) {
  const raw = unwrapRawPacket(packet);
  const ptr = raw.buffer_ptr();
  const len = raw.buffer_len();
  return new Uint8Array(assertLinearRange(ptr, len, "Packet"), ptr, len);
}

/**
 * Create a zero-copy read-only `Uint8ClampedArray` view directly into a BYTES or BUFFER packet's
 * WASM linear memory (useful for direct RGBA pixel inspection or Canvas rendering).
 */
export function viewPacketClamped(packet) {
  const raw = unwrapRawPacket(packet);
  const ptr = raw.buffer_ptr();
  const len = raw.buffer_len();
  return new Uint8ClampedArray(assertLinearRange(ptr, len, "Packet"), ptr, len);
}

/**
 * Create a zero-copy typed-array view matching the packet's `bufferDtype` (or `Uint8Array`
 * for `BYTES` packets).
 */
export function viewPacketTypedArray(packet) {
  const raw = unwrapRawPacket(packet);
  const ptr = raw.buffer_ptr();
  const len = raw.buffer_len();
  const dtype = raw.buffer_dtype();
  return buildTypedView(ptr, len, dtype >= 0 ? dtype : DType.U8, "Packet");
}

/**
 * Safely mutate a BYTES or BUFFER packet in place inside WASM linear memory.
 *
 * Uses LMFlow's Copy-on-Write (`make_mutable_builtin`):
 * - When `packet.refCount === 1`, **zero allocations and zero copies** happen.
 * - When `packet.refCount > 1`, LMFlow detaches a fresh aligned copy before giving you the view.
 *
 * @template T
 * @param {object} packet
 * @param {(view: ArrayBufferView, info: { ptr: number, byteLength: number, dtype: number, shape: number[], bytes: Uint8Array, clamped: Uint8ClampedArray }) => T} fn
 * @returns {T}
 */
export function withMutablePacketView(packet, fn) {
  const raw = unwrapRawPacket(packet);
  const ptr = raw.make_mutable_ptr();
  const byteLength = raw.buffer_len();
  const dtype = raw.buffer_dtype();
  const shape = Array.from(raw.buffer_shape());
  const buf = assertLinearRange(ptr, byteLength, "MutablePacket");
  const effectiveDtype = dtype >= 0 ? dtype : DType.U8;
  const view = buildTypedView(ptr, byteLength, effectiveDtype, "MutablePacket");
  const bytes = new Uint8Array(buf, ptr, byteLength);
  const clamped = new Uint8ClampedArray(buf, ptr, byteLength);
  return fn(view, { ptr, byteLength, dtype: effectiveDtype, shape, bytes, clamped });
}
