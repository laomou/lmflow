export type VisionMode = 'edges' | 'motion' | 'luma' | 'passthrough';
export type YuvPolicy = 'zero_copy_luma' | 'convert_to_rgba';
export type CameraFacing = 'back' | 'front';

export interface PipelineInitResult {
  ok: boolean;
  error: string;
  abiVersion: number;
}

export interface CameraStartResult {
  ok: boolean;
  error: string;
  facing: string;
  format: string;
  width: number;
  height: number;
}

export interface LifecycleResult {
  ok: boolean;
  error: string;
}

export interface OptionUpdateResult {
  ok: boolean;
  version: number;
  error: string;
}

export interface NodeOptionsResult {
  ok: boolean;
  version: number;
  json: string;
  error: string;
}

export interface OverlayPollResult {
  status: number;
  updated: boolean;
  bufferTooSmall: boolean;
  width: number;
  height: number;
  requiredBytes: number;
  seq: number;
}

export interface VisionHudMetrics {
  running: boolean;
  paused: boolean;
  cameraRunning: boolean;
  cameraFacing: string;
  cameraFormat: string;
  cameraWidth: number;
  cameraHeight: number;
  activeImageLeases: number;
  framesReceived: number;
  submittedFrames: number;
  droppedFrames: number;
  pollerDroppedFrames: number;
  processedFrames: number;
  zeroCopyFrames: number;
  convertedFrames: number;
  fps: number;
  lastLatencyMs: number;
  avgLatencyMs: number;
  procMs: number;
  edgeRatio: number;
  motionScore: number;
  roiDetected: boolean;
  roiX: number;
  roiY: number;
  roiW: number;
  roiH: number;
  inputWidth: number;
  inputHeight: number;
  overlayWidth: number;
  overlayHeight: number;
  overlaySeq: number;
  activeMode: string;
  edgeThreshold: number;
  motionThreshold: number;
  overlayAlpha: number;
  resizeWidth: number;
  resizeHeight: number;
  visionOptionsVersion: number;
  resizeOptionsVersion: number;
  pixelFormat: string;
  yuvPolicy: string;
  lastError: string;
}

export const initPipeline: (yaml: string, yuvPolicy?: YuvPolicy) => PipelineInitResult;
export const startCamera: (
  previewSurfaceId: string,
  facing?: CameraFacing,
  width?: number,
  height?: number
) => CameraStartResult;
export const stopCamera: () => void;
export const pausePipeline: () => LifecycleResult;
export const resumePipeline: () => LifecycleResult;
export const shutdown: () => void;
export const updateVisionOptions: (
  mode: string,
  edgeThreshold: number,
  overlayAlpha: number,
  motionThreshold?: number
) => OptionUpdateResult;
export const updateResizeDimensions: (width: number, height: number) => OptionUpdateResult;
export const setYuvPolicy: (policy: YuvPolicy) => void;
export const getNodeOptionsJson: (nodeName: string) => NodeOptionsResult;
export const pollOverlayFrameInto: (
  targetBuffer: ArrayBuffer,
  lastSeenSeq: number
) => OverlayPollResult;
export const pollMetrics: () => VisionHudMetrics;
export const submitSyntheticFrame: (
  width: number,
  height: number,
  seed: number,
  asRgba?: boolean
) => boolean;
