import { DType } from "./constants.mjs";
import { Packet, WasmLinearBuffer } from "./index.mjs";

/**
 * Write raw RGBA8 pixels directly into an 8-byte-aligned WASM linear-memory `Packet`
 * with shape `[height, width, 4]` and `DType.U8`.
 *
 * Automatically populates `width`, `height`, `channels=4`, and `format="rgba8"` metadata.
 */
export function writeRgbaToPacket(rgbaBytes, width, height, timestampUs) {
  const expected = width * height * 4;
  if (rgbaBytes.byteLength !== expected) {
    throw new RangeError(
      `RGBA byte length mismatch: expected ${expected} bytes for ${width}x${height}x4, got ${rgbaBytes.byteLength}`
    );
  }
  const pkt = Packet.allocBuffer(
    [height, width, 4],
    DType.U8,
    (_, linearBuf) => {
      linearBuf.writeFrom(rgbaBytes);
    },
    timestampUs
  );
  pkt
    .setMetadata("width", width)
    .setMetadata("height", height)
    .setMetadata("channels", 4)
    .setMetadata("format", "rgba8");
  return pkt;
}

/**
 * Create an RGBA `Packet` from a browser `ImageData` object (or `{ data, width, height }` duck type).
 */
export function imageDataToPacket(imageData, timestampUs) {
  return writeRgbaToPacket(imageData.data, imageData.width, imageData.height, timestampUs);
}

/**
 * Convert a WebCodecs `VideoFrame` into an RGBA8 LMFlow `Packet`.
 *
 * Fast path: when the browser supports `videoFrame.copyTo(dest, { format: "RGBA" })` directly,
 * pixels are written straight into LMFlow's WASM linear memory with zero intermediate JS arrays.
 * Fallback: draws the frame into a reusable `scratchCanvas` (`OffscreenCanvas` or `HTMLCanvasElement`)
 * and extracts RGBA pixels.
 *
 * @param {VideoFrame} videoFrame
 * @param {object} [options]
 * @param {number} [options.width] Target width (defaults to `videoFrame.displayWidth`)
 * @param {number} [options.height] Target height (defaults to `videoFrame.displayHeight`)
 * @param {HTMLCanvasElement | OffscreenCanvas} [options.scratchCanvas] Reusable canvas for resize/fallback
 * @param {boolean} [options.closeFrame=false] Close `videoFrame` automatically in a `finally` block
 */
export async function videoFrameToPacket(videoFrame, options = {}) {
  const targetW = options.width ?? videoFrame.displayWidth ?? videoFrame.codedWidth;
  const targetH = options.height ?? videoFrame.displayHeight ?? videoFrame.codedHeight;
  const ts = options.timestamp ?? BigInt(Math.trunc(videoFrame.timestamp ?? 0));
  const sameSize =
    targetW === (videoFrame.codedWidth ?? targetW) &&
    targetH === (videoFrame.codedHeight ?? targetH);

  try {
    if (
      sameSize &&
      typeof videoFrame.allocationSize === "function" &&
      typeof videoFrame.copyTo === "function"
    ) {
      try {
        const size = videoFrame.allocationSize({ format: "RGBA" });
        if (size === targetW * targetH * 4) {
          const linear = WasmLinearBuffer.alloc([targetH, targetW, 4], DType.U8);
          try {
            await videoFrame.copyTo(linear.asUint8Array(), { format: "RGBA" });
            const pkt = linear.intoPacket(ts);
            pkt
              .setMetadata("width", targetW)
              .setMetadata("height", targetH)
              .setMetadata("channels", 4)
              .setMetadata("format", "rgba8");
            return pkt;
          } catch (innerErr) {
            linear.dispose();
            throw innerErr;
          }
        }
      } catch {
        // Some browsers reject format conversion in VideoFrame.copyTo (e.g. NV12 -> RGBA); fall back to 2D canvas.
      }
    }

    const canvas =
      options.scratchCanvas ??
      (typeof OffscreenCanvas !== "undefined"
        ? new OffscreenCanvas(targetW, targetH)
        : document.createElement("canvas"));
    if (canvas.width !== targetW) canvas.width = targetW;
    if (canvas.height !== targetH) canvas.height = targetH;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(videoFrame, 0, 0, targetW, targetH);
    const imgData = ctx.getImageData(0, 0, targetW, targetH);
    return writeRgbaToPacket(imgData.data, targetW, targetH, ts);
  } finally {
    if (options.closeFrame && typeof videoFrame.close === "function") {
      videoFrame.close();
    }
  }
}

/**
 * Capture an RGBA8 frame from `HTMLVideoElement`, `ImageBitmap`, `HTMLCanvasElement`, or
 * `OffscreenCanvas` into an LMFlow `Packet`, reusing `scratchCanvas` to minimize GC pressure.
 */
export function captureFrameToPacket(source, scratchCanvas, options = {}) {
  const width = options.width ?? source.videoWidth ?? source.width;
  const height = options.height ?? source.videoHeight ?? source.height;
  if (!width || !height) {
    throw new Error("Media source has zero dimensions (video metadata may not be loaded yet)");
  }
  const canvas =
    scratchCanvas ??
    (typeof OffscreenCanvas !== "undefined"
      ? new OffscreenCanvas(width, height)
      : document.createElement("canvas"));
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, width, height);
  const imgData = ctx.getImageData(0, 0, width, height);
  const ts = options.timestamp ?? BigInt(Math.trunc(performance.now() * 1000));
  return writeRgbaToPacket(imgData.data, width, height, ts);
}

/**
 * Render an LMFlow image `Packet` (`[H, W, 4]` RGBA8 or `[H, W]` / `[H, W, 1]` Gray8)
 * onto an `HTMLCanvasElement` / `OffscreenCanvas` or its 2D context.
 */
export function renderPacketToCanvas(packet, canvasOrCtx) {
  const shape = packet.bufferShape;
  if (shape.length < 2) {
    throw new RangeError(`Expected 2D/3D image buffer packet, got shape [${shape.join(", ")}]`);
  }
  const height = shape[0];
  const width = shape[1];
  const channels = shape.length === 3 ? shape[2] : 1;

  const ctx =
    typeof canvasOrCtx.putImageData === "function"
      ? canvasOrCtx
      : canvasOrCtx.getContext("2d");
  const canvas = ctx.canvas;
  if (canvas) {
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
  }

  const imgData = ctx.createImageData(width, height);
  const src = packet.viewBytes();
  if (channels === 4) {
    imgData.data.set(src);
  } else if (channels === 3) {
    const dst = imgData.data;
    for (let s = 0, d = 0; s < src.length; s += 3, d += 4) {
      dst[d] = src[s];
      dst[d + 1] = src[s + 1];
      dst[d + 2] = src[s + 2];
      dst[d + 3] = 255;
    }
  } else if (channels === 1) {
    const dst = imgData.data;
    for (let s = 0, d = 0; s < src.length; s += 1, d += 4) {
      const v = src[s];
      dst[d] = v;
      dst[d + 1] = v;
      dst[d + 2] = v;
      dst[d + 3] = 255;
    }
  } else {
    throw new RangeError(`Unsupported channel count ${channels} for canvas rendering`);
  }
  ctx.putImageData(imgData, 0, 0);
  return { width, height, channels };
}

/**
 * Browser camera driver wrapping `navigator.mediaDevices.getUserMedia` +
 * `requestVideoFrameCallback` (with `requestAnimationFrame` fallback) and in-flight
 * backpressure dropping so camera capture never builds unbounded lag.
 */
export class CameraStream {
  #video;
  #stream = null;
  #scratchCanvas = null;
  #running = false;
  #inFlight = false;
  #droppedFrames = 0;
  #capturedFrames = 0;
  #rafId = null;
  #rvfcId = null;
  #options;

  constructor(options = {}) {
    this.#options = {
      width: options.width ?? 640,
      height: options.height ?? 480,
      facingMode: options.facingMode ?? "user",
      frameRate: options.frameRate ?? 30,
      videoElement: options.videoElement ?? null,
      useVideoFrame: options.useVideoFrame ?? typeof VideoFrame === "function",
    };
    this.#video =
      this.#options.videoElement ??
      (typeof document !== "undefined" ? document.createElement("video") : null);
  }

  get videoElement() {
    return this.#video;
  }

  get isRunning() {
    return this.#running;
  }

  get stats() {
    return {
      capturedFrames: this.#capturedFrames,
      droppedFrames: this.#droppedFrames,
      inFlight: this.#inFlight,
    };
  }

  /**
   * Open the camera and invoke `onFrame(frame)` for every captured frame.
   *
   * `frame` is `{ width, height, timestampUs, rgba: Uint8ClampedArray }` when `mode: "rgba"`
   * (ideal for Transferable Worker delivery) or a live `Packet` when `mode: "packet"`.
   */
  async start(onFrame, options = {}) {
    if (this.#running) return;
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("CameraStream requires browser navigator.mediaDevices.getUserMedia");
    }
    const mode = options.mode ?? "packet";
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        width: { ideal: this.#options.width },
        height: { ideal: this.#options.height },
        facingMode: this.#options.facingMode,
        frameRate: { ideal: this.#options.frameRate },
      },
    });
    this.#stream = stream;
    this.#video.srcObject = stream;
    this.#video.muted = true;
    this.#video.playsInline = true;
    await this.#video.play();

    const actualW = this.#options.width || this.#video.videoWidth;
    const actualH = this.#options.height || this.#video.videoHeight;
    this.#scratchCanvas =
      typeof OffscreenCanvas !== "undefined"
        ? new OffscreenCanvas(actualW, actualH)
        : document.createElement("canvas");
    this.#scratchCanvas.width = actualW;
    this.#scratchCanvas.height = actualH;
    this.#running = true;

    const tick = async (timestampUs) => {
      if (!this.#running) return;
      if (this.#inFlight) {
        this.#droppedFrames += 1;
        this.#scheduleNext(tick);
        return;
      }
      this.#inFlight = true;
      this.#capturedFrames += 1;
      try {
        if (mode === "rgba") {
          const ctx = this.#scratchCanvas.getContext("2d", { willReadFrequently: true });
          ctx.drawImage(this.#video, 0, 0, actualW, actualH);
          const img = ctx.getImageData(0, 0, actualW, actualH);
          await onFrame({
            width: actualW,
            height: actualH,
            timestampUs: BigInt(Math.trunc(timestampUs)),
            rgba: img.data,
          });
        } else if (this.#options.useVideoFrame && typeof VideoFrame === "function") {
          const vf = new VideoFrame(this.#video, { timestamp: Math.trunc(timestampUs) });
          const pkt = await videoFrameToPacket(vf, {
            width: actualW,
            height: actualH,
            scratchCanvas: this.#scratchCanvas,
            closeFrame: true,
          });
          await onFrame(pkt);
        } else {
          const pkt = captureFrameToPacket(this.#video, this.#scratchCanvas, {
            width: actualW,
            height: actualH,
            timestamp: BigInt(Math.trunc(timestampUs)),
          });
          await onFrame(pkt);
        }
      } finally {
        this.#inFlight = false;
        if (this.#running) {
          this.#scheduleNext(tick);
        }
      }
    };

    this.#scheduleNext(tick);
  }

  #scheduleNext(tick) {
    if (typeof this.#video.requestVideoFrameCallback === "function") {
      this.#rvfcId = this.#video.requestVideoFrameCallback((now, meta) => {
        const tsUs = (meta?.mediaTime != null ? meta.mediaTime * 1e6 : now * 1000);
        void tick(tsUs);
      });
    } else if (typeof requestAnimationFrame === "function") {
      this.#rafId = requestAnimationFrame((now) => {
        void tick(now * 1000);
      });
    }
  }

  stop() {
    this.#running = false;
    if (this.#rvfcId !== null && typeof this.#video?.cancelVideoFrameCallback === "function") {
      this.#video.cancelVideoFrameCallback(this.#rvfcId);
      this.#rvfcId = null;
    }
    if (this.#rafId !== null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(this.#rafId);
      this.#rafId = null;
    }
    if (this.#stream) {
      for (const track of this.#stream.getTracks()) {
        track.stop();
      }
      this.#stream = null;
    }
    if (this.#video) {
      this.#video.srcObject = null;
    }
  }
}
