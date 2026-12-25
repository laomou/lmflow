/**
 * Built-in constants mirroring lmflow/core ABI v6 definitions (flow.h / packet.rs / status.rs / timestamp.rs).
 */

export const TypeId = Object.freeze({
  NONE: 0n,
  EMPTY: 0n,
  BYTES: 1n,
  I64: 2n,
  F64: 3n,
  BOOL: 4n,
  STRING: 5n,
  BUFFER: 6n,
  HOST_OBJECT: 7n,
});

export const DType = Object.freeze({
  U8: 0,
  I8: 1,
  U16: 2,
  I16: 3,
  I32: 4,
  I64: 5,
  F16: 6,
  F32: 7,
  F64: 8,
});

export const DTYPE_BYTE_SIZE = Object.freeze({
  [DType.U8]: 1,
  [DType.I8]: 1,
  [DType.U16]: 2,
  [DType.I16]: 2,
  [DType.I32]: 4,
  [DType.I64]: 8,
  [DType.F16]: 2,
  [DType.F32]: 4,
  [DType.F64]: 8,
});

export const DTYPE_NAME = Object.freeze({
  [DType.U8]: "uint8",
  [DType.I8]: "int8",
  [DType.U16]: "uint16",
  [DType.I16]: "int16",
  [DType.I32]: "int32",
  [DType.I64]: "int64",
  [DType.F16]: "float16",
  [DType.F32]: "float32",
  [DType.F64]: "float64",
});

export const State = Object.freeze({
  CREATED: 0,
  INITIALIZED: 1,
  RUNNING: 2,
  DRAINING: 3,
  TERMINATED: 4,
});

export const TerminationKind = Object.freeze({
  NORMAL: 0,
  ERROR: 1,
  CANCELLED: 2,
});

export const LogLevel = Object.freeze({
  ERROR: 0,
  WARN: 1,
  INFO: 2,
  DEBUG: 3,
});

export const StatusCode = Object.freeze({
  OK: 0,
  INVALID_ARG: 1,
  NOT_FOUND: 2,
  KERNEL: 3,
  PANIC: 4,
  WOULD_BLOCK: 5,
  TIMEOUT: 6,
  CANCELLED: 7,
  CLOSED: 8,
  ABI: 9,
  UNSUPPORTED: 10,
  STATE: 11,
});

export const Timestamp = Object.freeze({
  UNSET: -9223372036854775808n,
  UNSTARTED: -9223372036854775807n,
  PRE_STREAM: -9223372036854775806n,
  MIN: -9223372036854775805n,
  MAX: 9223372036854775804n,
  POST_STREAM: 9223372036854775805n,
  ONE_OVER_POST_STREAM: 9223372036854775806n,
  DONE: 9223372036854775807n,
});

/**
 * Resolve a TypedArray constructor for an LMFlow DType code.
 * Returns Uint8Array for packed/raw dtypes (F16).
 */
export function typedArrayCtorForDType(dtype) {
  switch (dtype) {
    case DType.U8:
      return Uint8Array;
    case DType.I8:
      return Int8Array;
    case DType.U16:
      return Uint16Array;
    case DType.I16:
      return Int16Array;
    case DType.I32:
      return Int32Array;
    case DType.I64:
      return BigInt64Array;
    case DType.F32:
      return Float32Array;
    case DType.F64:
      return Float64Array;
    default:
      return Uint8Array;
  }
}

export function inferDTypeFromTypedArray(arr) {
  if (arr instanceof Uint8Array || arr instanceof Uint8ClampedArray) return DType.U8;
  if (arr instanceof Int8Array) return DType.I8;
  if (arr instanceof Uint16Array) return DType.U16;
  if (arr instanceof Int16Array) return DType.I16;
  if (arr instanceof Int32Array) return DType.I32;
  if (arr instanceof BigInt64Array) return DType.I64;
  if (arr instanceof Float32Array) return DType.F32;
  if (arr instanceof Float64Array) return DType.F64;
  throw new TypeError(`Unsupported TypedArray for LMFlow buffer: ${arr?.constructor?.name}`);
}

export function toBigIntTimestamp(ts) {
  if (ts === undefined || ts === null) return undefined;
  if (typeof ts === "bigint") return ts;
  if (typeof ts === "number") {
    if (!Number.isFinite(ts)) {
      throw new RangeError(`Timestamp must be a finite integer, got ${ts}`);
    }
    return BigInt(Math.trunc(ts));
  }
  throw new TypeError(`Expected number or bigint timestamp, got ${typeof ts}`);
}
