/**
 * Reusable JS vision & math kernels for tests and the browser demo.
 * Registered dynamically via registerKernel() — zero built-in kernels in lmflow/web Rust crate.
 */
export function registerKernels(lmflow) {
  const { DType, Packet, WasmLinearBuffer } = lmflow;

  lmflow.registerKernel("JsMultiply", {
    getContract(c) {
      c.setInputType(0, "f64");
      c.setOutputType(0, "f64");
    },
    create() {
      let factor = 1.0;
      return {
        initialize(ctx) {
          factor = ctx.optionF64("factor", 2.0);
        },
        process(ctx) {
          const pkt = ctx.input(0);
          if (!pkt) return;
          const out = Packet.f64(pkt.asF64() * factor, pkt.timestamp);
          ctx.emitTake(0, out);
          out.dispose();
          pkt.dispose();
        },
      };
    },
  });

  // RGBA8 [H, W, 4] -> Gray8 [H, W, 1] using zero-copy WASM linear memory views
  lmflow.registerKernel("JsRgbaToGray", {
    getContract(c) {
      c.setInputType(0, "buffer");
      c.setOutputType(0, "buffer");
    },
    process(ctx) {
      const pkt = ctx.input(0);
      if (!pkt) return;
      const [h, w, ch] = pkt.bufferShape;
      if (ch !== 4) {
        pkt.dispose();
        ctx.setError(`JsRgbaToGray expected 4 channels, got ${ch}`);
        return;
      }
      const src = pkt.viewBytes();
      const outBuf = WasmLinearBuffer.alloc([h, w, 1], DType.U8);
      const dst = outBuf.asUint8Array();
      const pixels = w * h;
      for (let i = 0; i < pixels; i++) {
        const s = i * 4;
        dst[i] = (src[s] * 77 + src[s + 1] * 150 + src[s + 2] * 29) >> 8;
      }
      const outPkt = outBuf.intoPacket(pkt.timestamp);
      outPkt.setMetadata("width", w).setMetadata("height", h).setMetadata("format", "gray8");
      ctx.emitTake(0, outPkt);
      outPkt.dispose();
      pkt.dispose();
    },
  });

  // Gray8 [H, W, 1] -> RGBA8 [H, W, 4] Sobel edge visualization
  lmflow.registerKernel("JsSobelEdge", {
    getContract(c) {
      c.setInputType(0, "buffer");
      c.setOutputType(0, "buffer");
    },
    create() {
      let gain = 1.0;
      return {
        initialize(ctx) {
          gain = ctx.optionF64("gain", 1.0);
        },
        process(ctx) {
          const pkt = ctx.input(0);
          if (!pkt) return;
          const [h, w] = pkt.bufferShape;
          const src = pkt.viewBytes();
          const outBuf = WasmLinearBuffer.alloc([h, w, 4], DType.U8);
          const dst = outBuf.asUint8Array();
          for (let y = 1; y < h - 1; y++) {
            const rowUp = (y - 1) * w;
            const rowMid = y * w;
            const rowDn = (y + 1) * w;
            for (let x = 1; x < w - 1; x++) {
              const gx =
                -src[rowUp + x - 1] +
                src[rowUp + x + 1] -
                2 * src[rowMid + x - 1] +
                2 * src[rowMid + x + 1] -
                src[rowDn + x - 1] +
                src[rowDn + x + 1];
              const gy =
                -src[rowUp + x - 1] -
                2 * src[rowUp + x] -
                src[rowUp + x + 1] +
                src[rowDn + x - 1] +
                2 * src[rowDn + x] +
                src[rowDn + x + 1];
              let mag = Math.abs(gx) + Math.abs(gy);
              mag = Math.min(255, Math.trunc(mag * gain));
              const d = (rowMid + x) * 4;
              dst[d] = mag;
              dst[d + 1] = Math.min(255, Math.trunc(mag * 0.9));
              dst[d + 2] = Math.min(255, Math.trunc(mag * 1.15));
              dst[d + 3] = 255;
            }
          }
          // Make border opaque black
          for (let x = 0; x < w; x++) {
            dst[x * 4 + 3] = 255;
            dst[((h - 1) * w + x) * 4 + 3] = 255;
          }
          for (let y = 0; y < h; y++) {
            dst[(y * w) * 4 + 3] = 255;
            dst[(y * w + w - 1) * 4 + 3] = 255;
          }
          const outPkt = outBuf.intoPacket(pkt.timestamp);
          outPkt.setMetadata("width", w).setMetadata("height", h).setMetadata("format", "rgba8");
          ctx.counterAdd("sobel_frames", 1);
          ctx.emitTake(0, outPkt);
          outPkt.dispose();
          pkt.dispose();
        },
      };
    },
  });
}
