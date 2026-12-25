import type { DTypeCode, Packet } from "./index.d.ts";

export type TypedArray =
  | Uint8Array
  | Uint8ClampedArray
  | Int8Array
  | Uint16Array
  | Int16Array
  | Uint32Array
  | Int32Array
  | Float32Array
  | Float64Array
  | BigInt64Array
  | BigUint64Array;

export interface MutableViewInfo {
  ptr: number;
  byteLength: number;
  dtype: number;
  shape: number[];
  bytes: Uint8Array;
  clamped: Uint8ClampedArray;
}

export declare class WasmLinearBuffer {
  static alloc(shape: readonly number[], dtype?: DTypeCode): WasmLinearBuffer;
  readonly ptr: number;
  readonly byteLength: number;
  readonly dtype: number;
  readonly shape: number[];
  readonly elementCount: number;
  asUint8Array(): Uint8Array;
  asUint8ClampedArray(): Uint8ClampedArray;
  asFloat32Array(): Float32Array;
  asTypedArray(): TypedArray;
  writeFrom(source: ArrayBufferView): this;
  intoRawPacket(timestamp?: number | bigint): unknown;
  intoPacket(timestamp?: number | bigint): Packet;
  dispose(): void;
  [Symbol.dispose](): void;
}

export declare function viewPacketBytes(packet: Packet): Uint8Array;
export declare function viewPacketClamped(packet: Packet): Uint8ClampedArray;
export declare function viewPacketTypedArray(packet: Packet): TypedArray;
export declare function withMutablePacketView<T>(
  packet: Packet,
  fn: (view: TypedArray, info: MutableViewInfo) => T
): T;
