import type { DTypeCode, Graph, Packet, Poller, TimestampInput } from "./index.d.ts";

export interface AsyncStage<TIn = any, TOut = any> {
  name: string;
  run(input: TIn): Promise<TOut> | TOut;
}

export interface GraphStageConfig {
  name: string;
  graph: Graph;
  pollers: Record<string, Poller>;
  defaultInputPort?: string;
  defaultOutputPort?: string;
  disposeInputs?: boolean;
}

export declare function createGraphStage(config: GraphStageConfig): AsyncStage;

export interface OnnxStageConfig {
  name?: string;
  session: { run(feeds: Record<string, any>): Promise<Record<string, any>> };
  ort: { Tensor: new (type: string, data: ArrayBufferView, dims: readonly number[]) => any };
  inputMap?: Record<string, string>;
  outputMap?: Record<string, string>;
  singleInputName?: string;
  singleOutputName?: string;
  copyInput?: boolean;
  disposeInputs?: boolean;
}

export declare function createOnnxStage(config: OnnxStageConfig): AsyncStage;

export interface WebGpuStageHelpers {
  device: unknown;
  uploadPacket(packet: Packet, gpuBuffer: unknown, bufferOffset?: number): number;
  createPacketFromBuffer(
    shape: readonly number[],
    dtype: DTypeCode,
    arrayBufferOrView: ArrayBuffer | ArrayBufferView,
    timestamp?: TimestampInput
  ): Packet;
}

export interface WebGpuStageConfig {
  name?: string;
  device: { queue: { writeBuffer(...args: any[]): void } };
  run: (input: any, gpu: WebGpuStageHelpers) => Promise<any>;
  disposeInputs?: boolean;
}

export declare function createWebGpuStage(config: WebGpuStageConfig): AsyncStage;

export interface StageMetric {
  name: string;
  calls: number;
  errors: number;
  totalMs: number;
  maxMs: number;
  avgMs: number;
}

export interface AsyncStagePipelineOptions {
  maxInFlight?: number;
  dropPolicy?: "queue" | "drop_newest";
}

export declare class AsyncStagePipeline {
  constructor(
    stages: Array<AsyncStage | ((input: any) => any | Promise<any>)>,
    options?: AsyncStagePipelineOptions
  );
  readonly inFlight: number;
  readonly droppedCount: number;
  stageMetrics(): StageMetric[];
  process<TOut = any>(input: any): Promise<{ dropped: boolean; output: TOut | null }>;
}
