import { DType, TypeId } from "./constants.mjs";
import { Packet } from "./index.mjs";

/**
 * Encode an LMFlow `Packet` into a structured-clone-friendly object plus a Transferable
 * `ArrayBuffer[]` list so payload bytes move across Web Worker / worker_threads boundaries
 * without an extra copy.
 *
 * Never transfers `WebAssembly.Memory.buffer` directly (which would detach the heap).
 *
 * @param {Packet} packet
 * @returns {{ payload: object, transfer: ArrayBuffer[] }}
 */
export function encodePacketForTransfer(packet) {
  const transfer = [];
  const metadata = packet.metadataObject();
  const ts = packet.timestamp;
  const tid = packet.typeId;

  if (packet.isEmpty || tid === TypeId.EMPTY) {
    return { payload: { kind: "empty", ts, metadata }, transfer };
  }
  if (tid === TypeId.I64) {
    return { payload: { kind: "i64", value: packet.asI64(), ts, metadata }, transfer };
  }
  if (tid === TypeId.F64) {
    return { payload: { kind: "f64", value: packet.asF64(), ts, metadata }, transfer };
  }
  if (tid === TypeId.BOOL) {
    return { payload: { kind: "bool", value: packet.asBool(), ts, metadata }, transfer };
  }
  if (tid === TypeId.STRING) {
    return { payload: { kind: "string", value: packet.asString(), ts, metadata }, transfer };
  }
  if (tid === TypeId.BYTES) {
    const bytes = packet.copyBytes() ?? new Uint8Array(0);
    if (bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength) {
      transfer.push(bytes.buffer);
    }
    return {
      payload: {
        kind: "bytes",
        buffer: bytes.buffer,
        byteOffset: bytes.byteOffset,
        byteLength: bytes.byteLength,
        ts,
        metadata,
      },
      transfer,
    };
  }
  if (tid === TypeId.BUFFER) {
    const bytes = packet.copyBytes() ?? new Uint8Array(0);
    if (bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength) {
      transfer.push(bytes.buffer);
    }
    return {
      payload: {
        kind: "buffer",
        buffer: bytes.buffer,
        byteOffset: bytes.byteOffset,
        byteLength: bytes.byteLength,
        shape: packet.bufferShape,
        dtype: packet.bufferDtype,
        ts,
        metadata,
      },
      transfer,
    };
  }

  throw new TypeError(`Packet type "${packet.typeName}" (id=${tid}) cannot be serialized across worker boundaries`);
}

/**
 * Normalize a user-supplied value or plain descriptor into a transferable packet payload.
 * Accepts:
 * - An LMFlow `Packet` instance (if the main thread also initialized WASM)
 * - A plain descriptor:
 *   `{ kind: "i64"|"f64"|"bool"|"string"|"bytes"|"buffer"|"empty", value?, data?, shape?, dtype?, ts?, metadata? }`
 */
export function encodeInputDescriptor(input, options = {}) {
  if (input && typeof input._rawHandle === "function") {
    return encodePacketForTransfer(input);
  }
  if (!input || typeof input !== "object") {
    throw new TypeError("Worker input must be a Packet or a SerializedPacket descriptor object");
  }
  const transfer = [];
  const ts = input.ts ?? input.timestamp;
  const metadata = input.metadata ?? {};

  if (input.kind === "buffer") {
    const src = input.data ?? input.buffer;
    let bytes;
    if (src instanceof ArrayBuffer) {
      bytes = new Uint8Array(src, input.byteOffset ?? 0, input.byteLength ?? src.byteLength);
    } else if (ArrayBuffer.isView(src)) {
      bytes = new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
    } else {
      throw new TypeError("buffer input requires `data` (TypedArray) or `buffer` (ArrayBuffer)");
    }
    let outBuf = bytes.buffer;
    let outOffset = bytes.byteOffset;
    const outLen = bytes.byteLength;
    if (options.transfer) {
      if (outOffset !== 0 || outLen !== outBuf.byteLength) {
        const copy = bytes.slice();
        outBuf = copy.buffer;
        outOffset = 0;
      }
      transfer.push(outBuf);
    }
    return {
      payload: {
        kind: "buffer",
        buffer: outBuf,
        byteOffset: outOffset,
        byteLength: outLen,
        shape: Array.from(input.shape),
        dtype: input.dtype ?? DType.U8,
        ts,
        metadata,
      },
      transfer,
    };
  }

  if (input.kind === "bytes") {
    const src = input.data ?? input.buffer;
    let bytes;
    if (src instanceof ArrayBuffer) {
      bytes = new Uint8Array(src, input.byteOffset ?? 0, input.byteLength ?? src.byteLength);
    } else if (ArrayBuffer.isView(src)) {
      bytes = new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
    } else {
      throw new TypeError("bytes input requires `data` (TypedArray) or `buffer` (ArrayBuffer)");
    }
    let outBuf = bytes.buffer;
    let outOffset = bytes.byteOffset;
    const outLen = bytes.byteLength;
    if (options.transfer) {
      if (outOffset !== 0 || outLen !== outBuf.byteLength) {
        const copy = bytes.slice();
        outBuf = copy.buffer;
        outOffset = 0;
      }
      transfer.push(outBuf);
    }
    return {
      payload: {
        kind: "bytes",
        buffer: outBuf,
        byteOffset: outOffset,
        byteLength: outLen,
        ts,
        metadata,
      },
      transfer,
    };
  }

  return {
    payload: {
      kind: input.kind,
      value: input.value,
      ts,
      metadata,
    },
    transfer,
  };
}

/**
 * Decode a transferable payload received inside a Worker into a live LMFlow `Packet`.
 */
export function decodePacketInWorker(payload) {
  let pkt;
  switch (payload.kind) {
    case "empty":
      pkt = Packet.empty();
      break;
    case "i64":
      pkt = Packet.i64(payload.value, payload.ts);
      break;
    case "f64":
      pkt = Packet.f64(payload.value, payload.ts);
      break;
    case "bool":
      pkt = Packet.bool(payload.value, payload.ts);
      break;
    case "string":
      pkt = Packet.string(payload.value, payload.ts);
      break;
    case "bytes": {
      const view = new Uint8Array(payload.buffer, payload.byteOffset ?? 0, payload.byteLength);
      pkt = Packet.bytes(view, payload.ts);
      break;
    }
    case "buffer": {
      const view = new Uint8Array(payload.buffer, payload.byteOffset ?? 0, payload.byteLength);
      pkt = Packet.allocBuffer(
        payload.shape,
        payload.dtype ?? DType.U8,
        (_, linearBuf) => {
          linearBuf.writeFrom(view);
        },
        payload.ts
      );
      break;
    }
    default:
      throw new TypeError(`Unknown worker packet kind "${payload.kind}"`);
  }

  if (payload.metadata && typeof payload.metadata === "object") {
    for (const [k, v] of Object.entries(payload.metadata)) {
      if (v !== undefined && v !== null) {
        pkt.setMetadata(k, v);
      }
    }
  }
  return pkt;
}
