import type { MutableViewInfo, TypedArray } from "./zero_copy.d.ts";
export {
  WasmLinearBuffer,
  viewPacketBytes,
  viewPacketClamped,
  viewPacketTypedArray,
  withMutablePacketView,
} from "./zero_copy.d.ts";
export type { MutableViewInfo, TypedArray } from "./zero_copy.d.ts";

export declare const TypeId: Readonly<{
  NONE: 0n;
  EMPTY: 0n;
  BYTES: 1n;
  I64: 2n;
  F64: 3n;
  BOOL: 4n;
  STRING: 5n;
  BUFFER: 6n;
  HOST_OBJECT: 7n;
}>;

export declare const DType: Readonly<{
  U8: 0;
  I8: 1;
  U16: 2;
  I16: 3;
  I32: 4;
  I64: 5;
  F16: 6;
  F32: 7;
  F64: 8;
}>;

export type DTypeCode = (typeof DType)[keyof typeof DType];

export declare const DTYPE_BYTE_SIZE: Readonly<Record<number, number>>;
export declare const DTYPE_NAME: Readonly<Record<number, string>>;

export declare const State: Readonly<{
  CREATED: 0;
  INITIALIZED: 1;
  RUNNING: 2;
  DRAINING: 3;
  TERMINATED: 4;
}>;

export declare const TerminationKind: Readonly<{
  NORMAL: 0;
  ERROR: 1;
  CANCELLED: 2;
}>;

export declare const LogLevel: Readonly<{
  ERROR: 0;
  WARN: 1;
  INFO: 2;
  DEBUG: 3;
}>;

export declare const StatusCode: Readonly<{
  OK: 0;
  INVALID_ARG: 1;
  NOT_FOUND: 2;
  KERNEL: 3;
  PANIC: 4;
  WOULD_BLOCK: 5;
  TIMEOUT: 6;
  CANCELLED: 7;
  CLOSED: 8;
  ABI: 9;
  UNSUPPORTED: 10;
  STATE: 11;
}>;

export declare const Timestamp: Readonly<{
  UNSET: bigint;
  UNSTARTED: bigint;
  PRE_STREAM: bigint;
  MIN: bigint;
  MAX: bigint;
  POST_STREAM: bigint;
  ONE_OVER_POST_STREAM: bigint;
  DONE: bigint;
}>;

export type TimestampInput = number | bigint;
export type MetadataValue = boolean | number | bigint | string;
export type PortRef = number | string;
export type TypeSpec = bigint | number | string;
export type DotView = "topology" | "compact" | "diagnostics";
export type PollerOverflow = "drop_oldest" | "drop_newest" | "latest" | "block";

export interface InitOptions {
  wasm?: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module | Response;
}

export declare function initLmflow(options?: InitOptions): Promise<unknown>;
export declare function isInitialized(): boolean;
export declare function getWasmMemory(): WebAssembly.Memory;
export declare function abiVersion(): number;
export declare function sdkVersion(): string;
export declare function registeredKernels(): string[];
export declare function typeId(stableName: string): bigint;
export declare function typeName(id: bigint | number): string;
export declare function registerTypeDescriptor(stableName: string, size: number, align: number): bigint;
export declare function setLogCallback(callback: ((level: number, message: string) => void) | null | undefined): void;

export interface PreflightSummary {
  nodes: Array<{
    name: string;
    kernel: string;
    type: string;
    executor: string;
    inputPorts: string[];
    outputPorts: string[];
  }>;
  inputPorts: string[];
  outputPorts: string[];
  executors: Array<{
    name: string;
    type: string;
    numThreads: number;
  }>;
}

export declare function preflightYaml(yaml: string): PreflightSummary;
export declare function typedArrayCtorForDType(dtype: DTypeCode): new (buffer: ArrayBufferLike, byteOffset?: number, length?: number) => TypedArray;
export declare function inferDTypeFromTypedArray(arr: ArrayBufferView): DTypeCode;

export declare class Packet {
  static empty(): Packet;
  static i64(value: number | bigint, timestamp?: TimestampInput): Packet;
  static f64(value: number, timestamp?: TimestampInput): Packet;
  static bool(value: boolean, timestamp?: TimestampInput): Packet;
  static string(value: string, timestamp?: TimestampInput): Packet;
  static bytes(data: ArrayBufferView | ArrayBuffer | Iterable<number>, timestamp?: TimestampInput): Packet;
  static buffer(
    data: ArrayBufferView | ArrayBuffer,
    shape?: readonly number[],
    dtype?: DTypeCode,
    timestamp?: TimestampInput
  ): Packet;
  static allocBuffer(
    shape: readonly number[],
    dtype?: DTypeCode,
    writer?: (view: TypedArray, linearBuffer: import("./zero_copy.d.ts").WasmLinearBuffer) => void,
    timestamp?: TimestampInput
  ): Packet;
  static fromLinearBuffer(
    linearBuffer: import("./zero_copy.d.ts").WasmLinearBuffer,
    timestamp?: TimestampInput
  ): Packet;

  clone(): Packet;
  readonly isConsumed: boolean;
  readonly isEmpty: boolean;
  readonly typeId: bigint;
  readonly typeName: string;
  timestamp: bigint;
  withTimestamp(ts: TimestampInput): this;
  readonly byteSize: number;
  readonly refCount: number;

  asI64(): bigint | undefined;
  asNumber(): number | undefined;
  asF64(): number | undefined;
  asBool(): boolean | undefined;
  asString(): string | undefined;
  copyBytes(): Uint8Array | undefined;

  readonly bufferPtr: number;
  readonly bufferByteLength: number;
  readonly bufferDtype: number;
  readonly bufferShape: number[];
  readonly bufferStrides: number[];

  viewBytes(): Uint8Array;
  viewClamped(): Uint8ClampedArray;
  viewTypedArray(): TypedArray;
  mutateInPlace<T>(fn: (view: TypedArray, info: MutableViewInfo) => T): T;

  setMetadata(key: string, value: MetadataValue): this;
  setMetadataI64(key: string, value: number | bigint): this;
  setMetadataF64(key: string, value: number): this;
  hasMetadata(key: string): boolean;
  removeMetadata(key: string): boolean;
  metadataKeys(): string[];
  getMetadata(key: string): MetadataValue | undefined;
  metadataObject(): Record<string, MetadataValue>;

  dispose(): void;
  [Symbol.dispose](): void;
}

export declare class Contract {
  readonly numInputs: number;
  readonly numOutputs: number;
  inputIndex(name: string): number | undefined;
  outputIndex(name: string): number | undefined;
  inputId(tag: string, index?: number): number | undefined;
  outputId(tag: string, index?: number): number | undefined;
  inputName(idx: number): string | undefined;
  outputName(idx: number): string | undefined;
  setInputAny(port: PortRef): this;
  setOutputAny(port: PortRef): this;
  setInputType(port: PortRef, typeSpec: TypeSpec): this;
  setOutputType(port: PortRef, typeSpec: TypeSpec): this;
  requireSidePacket(name: string): this;
  setError(message: string): this;
}

export declare class Context {
  readonly nodeName: string;
  readonly kernelName: string;
  readonly numInputs: number;
  readonly numOutputs: number;
  readonly timestamp: bigint;
  readonly terminationKind: number;
  inputIndex(name: string): number | undefined;
  outputIndex(name: string): number | undefined;
  inputId(tag: string, index?: number): number | undefined;
  outputId(tag: string, index?: number): number | undefined;
  inputName(idx: number): string | undefined;
  outputName(idx: number): string | undefined;
  inputIsEmpty(port: PortRef): boolean;
  inputIsDone(port: PortRef): boolean;
  inputCount(port: PortRef): number;
  input(port: PortRef): Packet | null;
  inputAt(port: PortRef, k: number): Packet | null;
  takeInput(port: PortRef): Packet;
  takeInputAt(port: PortRef, k: number): Packet;
  emit(port: PortRef, packet: Packet): void;
  emitTake(port: PortRef, packet: Packet): void;
  forward(inPort: PortRef, outPort: PortRef): void;
  forwardAt(inPort: PortRef, k: number, outPort: PortRef): void;
  setNextTimestampBound(port: PortRef, bound: TimestampInput): void;
  hasOption(key: string): boolean;
  optionI64(key: string, defaultValue?: number | bigint): bigint;
  optionF64(key: string, defaultValue?: number): number;
  optionBool(key: string, defaultValue?: boolean): boolean;
  optionStr(key: string, defaultValue?: string): string;
  options(): Record<string, unknown>;
  option<T = unknown>(key: string, defaultValue?: T): T;
  hasSidePacket(name: string): boolean;
  sidePacket(name: string): Packet | null;
  log(level: number, message: string): void;
  setError(message: string): void;
  counterAdd(name: string, delta?: number | bigint): void;
}

export interface KernelInstance {
  initialize?(ctx: Context): void;
  beginRun?(ctx: Context): void;
  process(ctx: Context): void;
  endRun?(ctx: Context, terminationKind: number, errorMessage: string | null): void;
  shutdown?(ctx: Context): void;
}

export interface KernelClass {
  new (): KernelInstance;
  getContract?(contract: Contract): void;
}

export interface KernelFactorySpec {
  create(): KernelInstance;
  getContract?(contract: Contract): void;
}

export type KernelSpec =
  | ((ctx: Context) => void)
  | KernelClass
  | KernelFactorySpec
  | (KernelInstance & { getContract?(contract: Contract): void });

export declare function registerKernel(name: string, spec: KernelSpec): void;

export declare class Input {
  send(packet: Packet): void;
  sendTake(packet: Packet): void;
  trySend(packet: Packet): boolean;
  trySendTake(packet: Packet): boolean;
  close(): void;
  dispose(): void;
  [Symbol.dispose](): void;
}

export type PollerNextStatus =
  | { status: "packet"; packet: Packet }
  | { status: "pending" }
  | { status: "closed" };

export type PollerEvent =
  | { kind: "packet"; timestamp: bigint; packet: Packet }
  | { kind: "timestamp_bound"; timestamp: bigint }
  | { kind: "done"; timestamp: bigint };

export interface PollerOptions {
  capacity?: number;
  overflow?: PollerOverflow;
  observeTimestampBounds?: boolean;
}

export declare class Poller {
  tryNext(): Packet | null;
  tryNextStatus(): PollerNextStatus;
  tryNextEvent(): PollerEvent | null;
  drain(): Packet[];
  readonly isClosed: boolean;
  readonly isEmpty: boolean;
  close(): void;
  dispose(): void;
  [Symbol.dispose](): void;
}

export interface NodeStats {
  nodeName: string;
  kernelName: string;
  running: boolean;
  runningForUs: number;
  processed: number;
  errors: number;
  totalProcessUs: number;
  maxProcessUs: number;
  packetsIn: number;
  packetsOut: number;
  peakQueueDepth: number;
  queued: number;
}

export interface InputQueueStats {
  nodeName: string;
  portName: string;
  producerName: string;
  packetCapacity: number;
  queuedPackets: number;
  queuedBytes: number;
  reservedPackets: number;
  peakQueuedPackets: number;
  peakQueuedBytes: number;
  blocked: boolean;
  blockedForUs: number;
  blockEvents: number;
  totalBlockedUs: number;
}

export interface GraphOptions {
  autoDelegating?: boolean;
}

export declare class Graph {
  static fromYaml(yaml: string, options?: GraphOptions): Graph;
  input(port: string): Input;
  addPoller(port: string, options?: PollerOptions): Poller;
  observe(port: string, callback: (packet: Packet) => void, options?: { observeTimestampBounds?: boolean }): void;
  setSidePacket(name: string, packet: Packet): void;
  start(): void;
  reset(): void;
  pause(): void;
  resume(): void;
  readonly isPaused: boolean;
  readonly isIdle: boolean;
  cancel(): void;
  send(port: string, packet: Packet): void;
  sendTake(port: string, packet: Packet): void;
  trySend(port: string, packet: Packet): boolean;
  closeInput(port: string): void;
  closeAllInputs(): void;
  pumpStep(): boolean;
  pumpSteps(maxSteps: number): number;
  pumpAll(maxSteps?: number): number;
  runFrame(
    inputPort: string,
    packet: Packet,
    poller?: Poller,
    options?: { take?: boolean; maxSteps?: number }
  ): { steps: number; outputs: Packet[] };
  close(): void;
  dispose(): void;
  [Symbol.dispose](): void;

  readonly state: number;
  readonly stateName: string;
  readonly lastError: string | null;
  readonly nodeCount: number;
  nodeName(index: number): string | null;
  readonly nodeNames: Array<string | null>;
  nodeInputPortCount(index: number): number;
  readonly inputPortNames: string[];
  readonly outputPortNames: string[];
  readonly executorNames: string[];
  queueDepth(port: string): number | null;
  readonly totalQueued: number;
  readonly totalQueuedBytes: number;
  droppedCount(port: string): number | null;
  counterValue(name: string): bigint;
  counterNames(): string[];
  nodeStats(index: number): NodeStats | null;
  allNodeStats(): NodeStats[];
  inputQueueStats(nodeIndex: number, portIndex: number): InputQueueStats | null;
  toDot(view?: DotView): string;
  toChromeTrace(): string;
  dump(): string;
}

export interface CleanupFailure {
  phase: "initialize" | "begin_run" | "end_run" | "shutdown" | "destroy";
  node: string | null;
  kernel: string;
  code: number;
  error: string;
}

export interface CleanupReport {
  failures: CleanupFailure[];
}

export declare class KernelRunner {
  constructor(kernelName: string, inputPorts?: number, outputPorts?: number);
  setOptions(options: string | Record<string, unknown>): this;
  setSidePacket(name: string, packet: Packet): this;
  initialize(): this;
  beginRun(): this;
  addInput(port: number, packet: Packet): this;
  addInputTake(port: number, packet: Packet): this;
  process(timestamp?: TimestampInput): this;
  tryOutput(port?: number): Packet | null;
  endRun(kind?: number, errorMessage?: string): this;
  shutdown(): CleanupReport;
  cleanupReport(): CleanupReport;
  termination(): { kind: number; error: string | null } | null;
  dispose(): void;
  [Symbol.dispose](): void;
}
