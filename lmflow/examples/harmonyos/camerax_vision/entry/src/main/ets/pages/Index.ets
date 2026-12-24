import { common } from '@kit.AbilityKit';
import { image } from '@kit.ImageKit';
import { VisionHudMetrics, VisionMode, YuvPolicy } from 'liblmflow_camerax_vision.so';
import {
  createInitialMetrics,
  RESOLUTION_PRESETS,
  ResolutionPreset,
  VisionPipelineController
} from '../model/VisionPipelineController';

const MODES: VisionMode[] = ['edges', 'motion', 'luma', 'passthrough'];
const UI_POLL_INTERVAL_MS = 33;

@Entry
@Component
struct Index {
  @StorageProp('lmflow_app_foreground') @Watch('onAppForegroundChanged') appForeground: boolean = true;

  @State metrics: VisionHudMetrics = createInitialMetrics();
  @State activeMode: VisionMode = 'edges';
  @State edgeThreshold: number = 48;
  @State motionThreshold: number = 22;
  @State overlayAlpha: number = 185;
  @State selectedResIdx: number = 1;
  @State yuvPolicy: YuvPolicy = 'zero_copy_luma';
  @State isPaused: boolean = false;
  @State syntheticMode: boolean = false;
  @State permissionGranted: boolean = false;
  @State statusBanner: string = 'Initializing LMFlow native pipeline...';
  @State showControls: boolean = true;

  private controller: VisionPipelineController = new VisionPipelineController();
  private xComponentController: XComponentController = new XComponentController();
  private canvasSettings: RenderingContextSettings = new RenderingContextSettings(true);
  private overlayCtx: CanvasRenderingContext2D = new CanvasRenderingContext2D(this.canvasSettings);
  private pollTimerId: number = -1;
  private surfaceLoaded: boolean = false;
  private overlayCanvasW: number = 0;
  private overlayCanvasH: number = 0;

  async aboutToAppear(): Promise<void> {
    const context = getContext(this) as common.UIAbilityContext;
    const err = await this.controller.initialize(context);
    this.permissionGranted = this.controller.isPermissionGranted();
    this.statusBanner = err;
    if (this.permissionGranted && this.surfaceLoaded && !this.isPaused) {
      const startErr = this.controller.startCameraSession();
      if (startErr.length > 0) {
        this.statusBanner = startErr;
      }
    }
    this.startUiLoop();
  }

  aboutToDisappear(): void {
    this.stopUiLoop();
    this.controller.shutdown();
  }

  onPageShow(): void {
    if (!this.isPaused && this.appForeground) {
      const err = this.controller.resume();
      if (err.length > 0) {
        this.statusBanner = err;
      }
      this.startUiLoop();
    }
  }

  onPageHide(): void {
    this.stopUiLoop();
    this.controller.pause();
  }

  onAppForegroundChanged(): void {
    if (this.appForeground) {
      if (!this.isPaused) {
        const err = this.controller.resume();
        if (err.length > 0) {
          this.statusBanner = err;
        }
        this.startUiLoop();
      }
    } else {
      this.stopUiLoop();
      this.controller.pause();
    }
  }

  private startUiLoop(): void {
    if (this.pollTimerId >= 0) {
      return;
    }
    this.pollTimerId = setInterval(() => {
      if (this.isPaused) {
        return;
      }
      if (this.syntheticMode) {
        this.controller.stepSyntheticFrame();
      }
      const m = this.controller.pollMetrics();
      this.metrics = m;
      const overlay = this.controller.pollOverlay();
      if (overlay.updated || this.syntheticMode) {
        this.drawOverlay(overlay.pixelMap, m);
      }
    }, UI_POLL_INTERVAL_MS);
  }

  private stopUiLoop(): void {
    if (this.pollTimerId >= 0) {
      clearInterval(this.pollTimerId);
      this.pollTimerId = -1;
    }
  }

  private drawOverlay(pixelMap: image.PixelMap | null, m: VisionHudMetrics): void {
    const cw = this.overlayCanvasW;
    const ch = this.overlayCanvasH;
    if (cw <= 0 || ch <= 0) {
      return;
    }
    this.overlayCtx.clearRect(0, 0, cw, ch);
    if (pixelMap) {
      this.overlayCtx.drawImage(pixelMap, 0, 0, cw, ch);
    }
    if (m.roiDetected && m.roiW > 0 && m.roiH > 0) {
      const rx = m.roiX * cw;
      const ry = m.roiY * ch;
      const rw = m.roiW * cw;
      const rh = m.roiH * ch;
      this.overlayCtx.strokeStyle = '#00E676';
      this.overlayCtx.lineWidth = 2.5;
      this.overlayCtx.strokeRect(rx, ry, rw, rh);
    }
  }

  private applyLiveVisionOptions(): void {
    const err = this.controller.updateVisionOptions(
      this.activeMode,
      Math.round(this.edgeThreshold),
      Math.round(this.overlayAlpha),
      Math.round(this.motionThreshold)
    );
    if (err.length > 0) {
      this.statusBanner = err;
    }
  }

  private selectResolution(idx: number): void {
    this.selectedResIdx = idx;
    const preset: ResolutionPreset = RESOLUTION_PRESETS[idx];
    const err = this.controller.updateResizeDimensions(preset.width, preset.height);
    if (err.length > 0) {
      this.statusBanner = err;
    }
  }

  private togglePause(): void {
    if (this.isPaused) {
      this.isPaused = false;
      const err = this.controller.resume();
      this.statusBanner = err;
      this.startUiLoop();
    } else {
      this.isPaused = true;
      this.stopUiLoop();
      const err = this.controller.pause();
      this.statusBanner = err;
      this.metrics = this.controller.pollMetrics();
    }
  }

  private toggleSyntheticFeed(): void {
    this.syntheticMode = !this.syntheticMode;
    this.isPaused = false;
    const err = this.controller.setSyntheticMode(this.syntheticMode);
    this.statusBanner = err;
    this.startUiLoop();
  }

  private async retryPermission(): Promise<void> {
    const context = getContext(this) as common.UIAbilityContext;
    const granted = await this.controller.requestCameraPermission(context);
    this.permissionGranted = granted;
    if (granted) {
      this.syntheticMode = false;
      this.statusBanner = this.controller.startCameraSession();
    } else {
      this.statusBanner = 'CAMERA permission still denied. Use "Synthetic Feed" to verify pipeline execution.';
    }
  }

  build() {
    Stack({ alignContent: Alignment.TopStart }) {
      // Layer 1: Live HarmonyOS CameraKit XComponent surface
      XComponent({
        id: 'lmflow_camera_preview',
        type: XComponentType.SURFACE,
        controller: this.xComponentController
      })
        .width('100%')
        .height('100%')
        .backgroundColor('#0F141A')
        .onLoad(() => {
          this.surfaceLoaded = true;
          const sid = this.xComponentController.getXComponentSurfaceId();
          const err = this.controller.onPreviewSurfaceReady(sid);
          if (err.length > 0) {
            this.statusBanner = err;
          }
        })
        .onDestroy(() => {
          this.surfaceLoaded = false;
          this.controller.onPreviewSurfaceDestroyed();
        })

      // Layer 2: Reusable single-layer Canvas overlay (PixelMap + ROI box)
      Canvas(this.overlayCtx)
        .width('100%')
        .height('100%')
        .hitTestBehavior(HitTestMode.None)
        .onReady(() => {
          this.overlayCanvasW = this.overlayCtx.width;
          this.overlayCanvasH = this.overlayCtx.height;
        })
        .onAreaChange((_oldVal, newVal) => {
          this.overlayCanvasW = Number(newVal.width);
          this.overlayCanvasH = Number(newVal.height);
        })

      // Layer 3: Compact live telemetry HUD
      Column({ space: 4 }) {
        Row({ space: 8 }) {
          Text('LMFlow CameraKit')
            .fontColor('#FFFFFF')
            .fontSize(15)
            .fontWeight(FontWeight.Bold)
          Text('ABI v' + this.controller.getAbiVersion())
            .fontColor('#80CBC4')
            .fontSize(11)
          Blank()
          Text(this.isPaused ? 'PAUSED' : (this.syntheticMode ? 'SYNTHETIC' : 'LIVE'))
            .fontColor(this.isPaused ? '#FFD54F' : '#69F0AE')
            .fontSize(11)
            .fontWeight(FontWeight.Bold)
        }
        .width('100%')

        Text(
          'FPS ' + this.metrics.fps.toFixed(1) +
          ' | proc ' + this.metrics.procMs.toFixed(2) + 'ms' +
          ' | lat ' + this.metrics.avgLatencyMs.toFixed(1) + 'ms'
        )
          .fontColor('#E0F2F1')
          .fontSize(12)

        Text(
          'in ' + this.metrics.inputWidth + '×' + this.metrics.inputHeight +
          ' (' + this.metrics.pixelFormat + ')' +
          ' → out ' + this.metrics.overlayWidth + '×' + this.metrics.overlayHeight +
          ' | leases ' + this.metrics.activeImageLeases
        )
          .fontColor('#B0BEC5')
          .fontSize(11)

        Text(
          'sub ' + this.metrics.submittedFrames +
          ' | drop ' + this.metrics.droppedFrames +
          ' | pdrop ' + this.metrics.pollerDroppedFrames +
          ' | zc ' + this.metrics.zeroCopyFrames +
          ' | cvt ' + this.metrics.convertedFrames
        )
          .fontColor('#B0BEC5')
          .fontSize(11)

        Text(
          'mode ' + this.metrics.activeMode +
          ' (v' + this.metrics.visionOptionsVersion + ')' +
          ' | resize v' + this.metrics.resizeOptionsVersion +
          ' | edge ' + (this.metrics.edgeRatio * 100).toFixed(1) + '%' +
          ' | mot ' + this.metrics.motionScore.toFixed(1)
        )
          .fontColor('#90CAF9')
          .fontSize(11)

        if (this.statusBanner.length > 0) {
          Text(this.statusBanner)
            .fontColor('#FFAB91')
            .fontSize(11)
            .maxLines(3)
        }
      }
      .width('94%')
      .margin({ left: '3%', top: 14 })
      .padding(10)
      .backgroundColor('#AA0D1117')
      .borderRadius(10)

      // Layer 4: Bottom live control panel
      Column({ space: 8 }) {
        Row({ space: 6 }) {
          Button(this.isPaused ? 'Resume' : 'Pause')
            .fontSize(12)
            .height(32)
            .onClick(() => this.togglePause())

          Button('Flip Cam')
            .fontSize(12)
            .height(32)
            .enabled(this.permissionGranted && !this.syntheticMode)
            .onClick(() => {
              const err = this.controller.switchCamera();
              if (err.length > 0) {
                this.statusBanner = err;
              }
            })

          Button(this.syntheticMode ? 'Use Camera' : 'Synthetic Feed')
            .fontSize(12)
            .height(32)
            .onClick(() => this.toggleSyntheticFeed())

          if (!this.permissionGranted) {
            Button('Grant Cam')
              .fontSize(12)
              .height(32)
              .onClick(() => {
                this.retryPermission();
              })
          }

          Blank()
          Button(this.showControls ? 'Hide' : 'Tune')
            .fontSize(12)
            .height(32)
            .onClick(() => {
              this.showControls = !this.showControls;
            })
        }
        .width('100%')

        if (this.showControls) {
          // Mode selector (zero-downtime live options on 'analyze' node)
          Row({ space: 6 }) {
            ForEach(MODES, (mode: VisionMode) => {
              Button(mode)
                .fontSize(11)
                .height(28)
                .backgroundColor(this.activeMode === mode ? '#00897B' : '#37474F')
                .onClick(() => {
                  this.activeMode = mode;
                  this.applyLiveVisionOptions();
                })
            }, (mode: VisionMode) => mode)
          }
          .width('100%')

          // Resolution selector (zero-downtime live options on 'preprocess' ResizeKernel)
          Row({ space: 6 }) {
            Text('Resize:')
              .fontColor('#ECEFF1')
              .fontSize(11)
            ForEach(RESOLUTION_PRESETS, (preset: ResolutionPreset, idx: number) => {
              Button(preset.label)
                .fontSize(11)
                .height(26)
                .backgroundColor(this.selectedResIdx === idx ? '#1976D2' : '#37474F')
                .onClick(() => this.selectResolution(idx))
            }, (preset: ResolutionPreset) => preset.label)
            Blank()
            Button(this.yuvPolicy === 'zero_copy_luma' ? 'YUV: 0-Copy Y' : 'YUV: NV21→RGBA')
              .fontSize(10)
              .height(26)
              .backgroundColor('#455A64')
              .onClick(() => {
                this.yuvPolicy =
                  this.yuvPolicy === 'zero_copy_luma' ? 'convert_to_rgba' : 'zero_copy_luma';
                this.controller.setYuvPolicy(this.yuvPolicy);
              })
          }
          .width('100%')

          // Live sliders
          Row({ space: 8 }) {
            Text('Edge ' + Math.round(this.edgeThreshold))
              .fontColor('#ECEFF1')
              .fontSize(11)
              .width(66)
            Slider({ value: this.edgeThreshold, min: 8, max: 255, step: 1 })
              .layoutWeight(1)
              .onChange((v: number) => {
                this.edgeThreshold = v;
                this.applyLiveVisionOptions();
              })
          }
          .width('100%')

          Row({ space: 8 }) {
            Text('Alpha ' + Math.round(this.overlayAlpha))
              .fontColor('#ECEFF1')
              .fontSize(11)
              .width(66)
            Slider({ value: this.overlayAlpha, min: 0, max: 255, step: 1 })
              .layoutWeight(1)
              .onChange((v: number) => {
                this.overlayAlpha = v;
                this.applyLiveVisionOptions();
              })
          }
          .width('100%')

          Row({ space: 8 }) {
            Text('Motion ' + Math.round(this.motionThreshold))
              .fontColor('#ECEFF1')
              .fontSize(11)
              .width(66)
            Slider({ value: this.motionThreshold, min: 4, max: 120, step: 1 })
              .layoutWeight(1)
              .onChange((v: number) => {
                this.motionThreshold = v;
                this.applyLiveVisionOptions();
              })
          }
          .width('100%')
        }
      }
      .width('94%')
      .margin({ left: '3%', bottom: 18 })
      .padding(10)
      .backgroundColor('#CC0D1117')
      .borderRadius(12)
      .position({ x: 0, y: '100%' })
      .markAnchor({ x: 0, y: '100%' })
    }
    .width('100%')
    .height('100%')
    .backgroundColor('#0F141A')
  }
}
