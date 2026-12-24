import { abilityAccessCtrl, common, Permissions } from '@kit.AbilityKit';
import { image } from '@kit.ImageKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { util } from '@kit.ArkTS';
import nativeVision, {
  CameraFacing,
  VisionHudMetrics,
  VisionMode,
  YuvPolicy
} from 'liblmflow_camerax_vision.so';

const DOMAIN = 0xD001100;
const TAG = 'LMFlowVisionCtrl';
const CAMERA_PERMISSION: Permissions = 'ohos.permission.CAMERA';

export interface ResolutionPreset {
  label: string;
  width: number;
  height: number;
}

export const RESOLUTION_PRESETS: ResolutionPreset[] = [
  { label: '160×120', width: 160, height: 120 },
  { label: '320×240', width: 320, height: 240 },
  { label: '480×360', width: 480, height: 360 }
];

export function createInitialMetrics(): VisionHudMetrics {
  return {
    running: false,
    paused: false,
    cameraRunning: false,
    cameraFacing: 'back',
    cameraFormat: 'IDLE',
    cameraWidth: 0,
    cameraHeight: 0,
    activeImageLeases: 0,
    framesReceived: 0,
    submittedFrames: 0,
    droppedFrames: 0,
    pollerDroppedFrames: 0,
    processedFrames: 0,
    zeroCopyFrames: 0,
    convertedFrames: 0,
    fps: 0,
    lastLatencyMs: 0,
    avgLatencyMs: 0,
    procMs: 0,
    edgeRatio: 0,
    motionScore: 0,
    roiDetected: false,
    roiX: 0,
    roiY: 0,
    roiW: 0,
    roiH: 0,
    inputWidth: 0,
    inputHeight: 0,
    overlayWidth: 320,
    overlayHeight: 240,
    overlaySeq: 0,
    activeMode: 'edges',
    edgeThreshold: 48,
    motionThreshold: 22,
    overlayAlpha: 185,
    resizeWidth: 320,
    resizeHeight: 240,
    visionOptionsVersion: 0,
    resizeOptionsVersion: 0,
    pixelFormat: 'IDLE',
    yuvPolicy: 'zero_copy_luma',
    lastError: ''
  };
}

export interface OverlayFrameView {
  pixelMap: image.PixelMap | null;
  width: number;
  height: number;
  updated: boolean;
}

/**
 * Orchestrates HarmonyOS camera permission, native LMFlow VisionEngine lifecycle,
 * reusable zero-per-frame-allocation overlay PixelMap buffer, and synthetic fallback.
 *
 * All per-frame camera ingestion happens purely in native C++ (CameraSession ->
 * OH_ImageReceiverNative -> LMFlowBuffer). ArkTS only sends low-rate control calls
 * and polls the latest processed overlay + HUD metrics at UI refresh rate.
 */
export class VisionPipelineController {
  private context: common.UIAbilityContext | null = null;
  private previewSurfaceId: string = '';
  private initialized: boolean = false;
  private permissionGranted: boolean = false;
  private syntheticMode: boolean = false;
  private facing: CameraFacing = 'back';
  private yuvPolicy: YuvPolicy = 'zero_copy_luma';
  private abiVersion: number = 0;

  // Reusable overlay PixelMap + backing ArrayBuffer: allocated once per
  // (width, height) and updated in-place via writeBufferToPixelsSync().
  private overlayBuffer: ArrayBuffer = new ArrayBuffer(320 * 240 * 4);
  private overlayPixelMap: image.PixelMap | null = null;
  private overlayBufWidth: number = 0;
  private overlayBufHeight: number = 0;
  private lastOverlaySeq: number = 0;
  private syntheticSeed: number = 0;

  getAbiVersion(): number {
    return this.abiVersion;
  }

  isPermissionGranted(): boolean {
    return this.permissionGranted;
  }

  isSyntheticMode(): boolean {
    return this.syntheticMode;
  }

  getFacing(): CameraFacing {
    return this.facing;
  }

  getYuvPolicy(): YuvPolicy {
    return this.yuvPolicy;
  }

  async initialize(context: common.UIAbilityContext): Promise<string> {
    this.context = context;
    if (!this.initialized) {
      let yamlText = '';
      try {
        const rawBytes: Uint8Array =
          context.resourceManager.getRawFileContentSync('vision_pipeline.yaml');
        const decoder = util.TextDecoder.create('utf-8');
        yamlText = decoder.decodeToString(rawBytes);
      } catch (err) {
        return 'Failed to read rawfile/vision_pipeline.yaml: ' + String(err);
      }

      const initRes = nativeVision.initPipeline(yamlText, this.yuvPolicy);
      this.abiVersion = initRes.abiVersion;
      if (!initRes.ok) {
        return 'initPipeline failed: ' + initRes.error;
      }
      this.initialized = true;
      hilog.info(DOMAIN, TAG, 'LMFlow pipeline initialized (ABI v%{public}d)', this.abiVersion);
    }

    this.permissionGranted = await this.requestCameraPermission(context);
    if (!this.permissionGranted) {
      return 'Camera permission denied. Grant CAMERA permission or tap "Synthetic Feed" to test the native pipeline.';
    }
    return '';
  }

  async requestCameraPermission(context: common.UIAbilityContext): Promise<boolean> {
    try {
      const atManager = abilityAccessCtrl.createAtManager();
      const result = await atManager.requestPermissionsFromUser(context, [CAMERA_PERMISSION]);
      const granted =
        result.authResults.length > 0 &&
        result.authResults[0] === abilityAccessCtrl.GrantStatus.PERMISSION_GRANTED;
      this.permissionGranted = granted;
      return granted;
    } catch (err) {
      hilog.error(DOMAIN, TAG, 'Permission request failed: %{public}s', String(err));
      this.permissionGranted = false;
      return false;
    }
  }

  onPreviewSurfaceReady(surfaceId: string): string {
    this.previewSurfaceId = surfaceId;
    if (!this.initialized || this.syntheticMode || !this.permissionGranted) {
      return '';
    }
    return this.startCameraSession();
  }

  onPreviewSurfaceDestroyed(): void {
    this.previewSurfaceId = '';
    nativeVision.stopCamera();
  }

  startCameraSession(): string {
    if (!this.initialized) {
      return 'Pipeline not initialized';
    }
    if (!this.permissionGranted) {
      return 'Camera permission not granted';
    }
    this.syntheticMode = false;
    const res = nativeVision.startCamera(this.previewSurfaceId, this.facing, 640, 480);
    if (!res.ok) {
      hilog.error(DOMAIN, TAG, 'startCamera failed: %{public}s', res.error);
      return res.error;
    }
    hilog.info(
      DOMAIN,
      TAG,
      'CameraKit started: facing=%{public}s %{public}dx%{public}d fmt=%{public}s',
      res.facing,
      res.width,
      res.height,
      res.format
    );
    return '';
  }

  setSyntheticMode(enabled: boolean): string {
    this.syntheticMode = enabled;
    if (enabled) {
      nativeVision.stopCamera();
      const resumeRes = nativeVision.resumePipeline();
      return resumeRes.ok ? '' : resumeRes.error;
    }
    if (this.permissionGranted && this.previewSurfaceId.length > 0) {
      return this.startCameraSession();
    }
    return '';
  }

  switchCamera(): string {
    this.facing = this.facing === 'back' ? 'front' : 'back';
    if (this.syntheticMode || !this.permissionGranted) {
      return '';
    }
    return this.startCameraSession();
  }

  pause(): string {
    const res = nativeVision.pausePipeline();
    return res.ok ? '' : res.error;
  }

  resume(): string {
    const res = nativeVision.resumePipeline();
    if (!res.ok) {
      return res.error;
    }
    if (!this.syntheticMode && this.permissionGranted && this.previewSurfaceId.length > 0) {
      return this.startCameraSession();
    }
    return '';
  }

  updateVisionOptions(
    mode: VisionMode,
    edgeThreshold: number,
    overlayAlpha: number,
    motionThreshold: number
  ): string {
    const res = nativeVision.updateVisionOptions(mode, edgeThreshold, overlayAlpha, motionThreshold);
    return res.ok ? '' : res.error;
  }

  updateResizeDimensions(width: number, height: number): string {
    const res = nativeVision.updateResizeDimensions(width, height);
    return res.ok ? '' : res.error;
  }

  setYuvPolicy(policy: YuvPolicy): void {
    this.yuvPolicy = policy;
    nativeVision.setYuvPolicy(policy);
  }

  stepSyntheticFrame(): void {
    if (!this.initialized || !this.syntheticMode) {
      return;
    }
    this.syntheticSeed = (this.syntheticSeed + 1) & 0x7fffffff;
    nativeVision.submitSyntheticFrame(640, 480, this.syntheticSeed, false);
  }

  pollMetrics(): VisionHudMetrics {
    if (!this.initialized) {
      return createInitialMetrics();
    }
    return nativeVision.pollMetrics();
  }

  pollOverlay(): OverlayFrameView {
    if (!this.initialized) {
      return { pixelMap: this.overlayPixelMap, width: this.overlayBufWidth, height: this.overlayBufHeight, updated: false };
    }

    let poll = nativeVision.pollOverlayFrameInto(this.overlayBuffer, this.lastOverlaySeq);
    if (poll.bufferTooSmall && poll.requiredBytes > 0) {
      this.overlayBuffer = new ArrayBuffer(poll.requiredBytes);
      poll = nativeVision.pollOverlayFrameInto(this.overlayBuffer, this.lastOverlaySeq);
    }

    if (!poll.updated || poll.width <= 0 || poll.height <= 0) {
      return {
        pixelMap: this.overlayPixelMap,
        width: this.overlayBufWidth,
        height: this.overlayBufHeight,
        updated: false
      };
    }

    this.lastOverlaySeq = poll.seq;
    const expectedBytes = poll.width * poll.height * 4;
    if (this.overlayBuffer.byteLength < expectedBytes) {
      return {
        pixelMap: this.overlayPixelMap,
        width: this.overlayBufWidth,
        height: this.overlayBufHeight,
        updated: false
      };
    }

    // Reallocate PixelMap ONLY when the live resize dimensions change.
    if (!this.overlayPixelMap || this.overlayBufWidth !== poll.width || this.overlayBufHeight !== poll.height) {
      this.releaseOverlayPixelMap();
      const opts: image.InitializationOptions = {
        editable: true,
        pixelFormat: image.PixelMapFormat.RGBA_8888,
        size: { width: poll.width, height: poll.height },
        alphaType: image.AlphaType.UNPREMUL
      };
      this.overlayPixelMap = image.createPixelMapSync(this.overlayBuffer, opts);
      this.overlayBufWidth = poll.width;
      this.overlayBufHeight = poll.height;
    } else {
      this.overlayPixelMap.writeBufferToPixelsSync(this.overlayBuffer);
    }

    return {
      pixelMap: this.overlayPixelMap,
      width: this.overlayBufWidth,
      height: this.overlayBufHeight,
      updated: true
    };
  }

  shutdown(): void {
    this.releaseOverlayPixelMap();
    if (this.initialized) {
      nativeVision.shutdown();
      this.initialized = false;
    }
  }

  private releaseOverlayPixelMap(): void {
    if (this.overlayPixelMap) {
      try {
        this.overlayPixelMap.releaseSync();
      } catch (_err) {
        // Ignore teardown races on PixelMap release.
      }
      this.overlayPixelMap = null;
      this.overlayBufWidth = 0;
      this.overlayBufHeight = 0;
    }
  }
}
