import type { Packet, TimestampInput } from "./index.d.ts";

export declare function writeRgbaToPacket(
  rgbaBytes: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  timestampUs?: TimestampInput
): Packet;

export declare function imageDataToPacket(
  imageData: { data: Uint8Array | Uint8ClampedArray; width: number; height: number },
  timestampUs?: TimestampInput
): Packet;

export interface VideoFramePacketOptions {
  width?: number;
  height?: number;
  timestamp?: TimestampInput;
  scratchCanvas?: HTMLCanvasElement | OffscreenCanvas;
  closeFrame?: boolean;
}

export declare function videoFrameToPacket(
  videoFrame: VideoFrame,
  options?: VideoFramePacketOptions
): Promise<Packet>;

export declare function captureFrameToPacket(
  source: CanvasImageSource & { videoWidth?: number; videoHeight?: number; width?: number; height?: number },
  scratchCanvas?: HTMLCanvasElement | OffscreenCanvas,
  options?: { width?: number; height?: number; timestamp?: TimestampInput }
): Packet;

export declare function renderPacketToCanvas(
  packet: Packet,
  canvasOrCtx: HTMLCanvasElement | OffscreenCanvas | CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D
): { width: number; height: number; channels: number };

export interface CameraStreamOptions {
  width?: number;
  height?: number;
  facingMode?: "user" | "environment" | string;
  frameRate?: number;
  videoElement?: HTMLVideoElement | null;
  useVideoFrame?: boolean;
}

export interface CameraRgbaFrame {
  width: number;
  height: number;
  timestampUs: bigint;
  rgba: Uint8ClampedArray;
}

export declare class CameraStream {
  constructor(options?: CameraStreamOptions);
  readonly videoElement: HTMLVideoElement | null;
  readonly isRunning: boolean;
  readonly stats: {
    capturedFrames: number;
    droppedFrames: number;
    inFlight: boolean;
  };
  start(
    onFrame: (frame: Packet) => void | Promise<void>,
    options?: { mode?: "packet" }
  ): Promise<void>;
  start(
    onFrame: (frame: CameraRgbaFrame) => void | Promise<void>,
    options: { mode: "rgba" }
  ): Promise<void>;
  stop(): void;
}
