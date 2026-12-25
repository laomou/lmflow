import type {
  DTypeCode,
  DotView,
  MetadataValue,
  NodeStats,
  Packet,
  PollerOptions,
  PreflightSummary,
  TimestampInput,
} from "./index.d.ts";

export type SerializedPacket =
  | { kind: "empty"; ts?: TimestampInput; metadata?: Record<string, MetadataValue> }
  | { kind: "i64"; value: number | bigint; ts?: TimestampInput; metadata?: Record<string, MetadataValue> }
  | { kind: "f64"; value: number; ts?: TimestampInput; metadata?: Record<string, MetadataValue> }
  | { kind: "bool"; value: boolean; ts?: TimestampInput; metadata?: Record<string, MetadataValue> }
  | { kind: "string"; value: string; ts?: TimestampInput; metadata?: Record<string, MetadataValue> }
  | {
      kind: "bytes";
      buffer?: ArrayBuffer;
      data?: ArrayBufferView | ArrayBuffer;
      byteOffset?: number;
      byteLength?: number;
      ts?: TimestampInput;
      metadata?: Record<string, MetadataValue>;
    }
  | {
      kind: "buffer";
      buffer?: ArrayBuffer;
      data?: ArrayBufferView | ArrayBuffer;
      byteOffset?: number;
      byteLength?: number;
      shape: readonly number[];
      dtype?: DTypeCode;
      ts?: TimestampInput;
      metadata?: Record<string, MetadataValue>;
    };

export interface WorkerCreateOptions {
  entryUrl?: string | URL;
  wasm?: string | URL | ArrayBuffer | Uint8Array;
}

export interface WorkerGraphCreateOptions {
  autoDelegating?: boolean;
  subscribePorts?: string[];
  pollerOptions?: PollerOptions;
}

export interface WorkerSendOptions {
  transfer?: boolean;
  autoPump?: boolean;
  maxSteps?: number;
}

export declare class WorkerGraphClient {
  constructor(worker: Worker | unknown);
  static create(options?: WorkerCreateOptions): Promise<WorkerGraphClient>;
  init(options?: { wasm?: string | URL | ArrayBuffer | Uint8Array }): Promise<{
    abiVersion: number;
    sdkVersion: string;
    registeredKernels: string[];
  }>;
  loadKernelModule(moduleUrl: string | URL): Promise<{ registeredKernels: string[] }>;
  registeredKernels(): Promise<string[]>;
  preflightYaml(yaml: string): Promise<PreflightSummary>;
  createGraph(
    yaml: string,
    options?: WorkerGraphCreateOptions
  ): Promise<{
    nodeNames: Array<string | null>;
    inputPortNames: string[];
    outputPortNames: string[];
    executorNames: string[];
  }>;
  subscribeOutput(port: string, options?: PollerOptions): Promise<boolean>;
  onOutput(port: string, listener: (packet: SerializedPacket, port: string) => void): () => void;
  setSidePacket(name: string, packet: Packet | SerializedPacket, options?: { transfer?: boolean }): Promise<boolean>;
  start(): Promise<boolean>;
  reset(): Promise<boolean>;
  pause(): Promise<boolean>;
  resume(): Promise<boolean>;
  cancel(): Promise<boolean>;
  send(
    port: string,
    packet: Packet | SerializedPacket,
    options?: WorkerSendOptions
  ): Promise<{ steps: number }>;
  closeInput(port: string, options?: { autoPump?: boolean; maxSteps?: number }): Promise<{ steps: number }>;
  closeAllInputs(options?: { autoPump?: boolean; maxSteps?: number }): Promise<{ steps: number }>;
  pumpSteps(maxSteps?: number): Promise<{ steps: number }>;
  pumpAll(maxSteps?: number): Promise<{ steps: number }>;
  drainPoller(port: string): Promise<SerializedPacket[]>;
  allNodeStats(): Promise<NodeStats[]>;
  toDot(view?: DotView): Promise<string>;
  toChromeTrace(): Promise<string>;
  dump(): Promise<string>;
  state(): Promise<{
    state: number;
    stateName: string;
    isPaused: boolean;
    isIdle: boolean;
    totalQueued: number;
    totalQueuedBytes: number;
    lastError: string | null;
  }>;
  closeGraph(): Promise<boolean>;
  terminate(): Promise<void>;
}
