/**
 * Pure-JS LMFlow kernels for the browser demo.
 *
 * Works identically on the main thread and inside Dedicated Web Workers via
 * `workerClient.loadKernelModule(new URL("./kernels.mjs", import.meta.url))`.
 *
 * Notice: zero business kernels are baked into the WASM binary; all image ops
 * below are dynamically registered via @lmflow/web's `registerKernel()` and
 * read/write directly over WASM linear memory via zero-copy views.
 */
export function registerKernels(lmflow) {
  const { DType, WasmLinearBuffer } = lmflow;

  // RGBA8 [H, W, 4] -> Gray8 [H, W, 1]
  lmflow.registerKernel("DemoRgbaToGray", {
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
        ctx.setError(`DemoRgbaToGray expects [H, W, 4], got channels=${ch}`);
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
      const out = outBuf.intoPacket(pkt.timestamp);
      out.setMetadata("width", w).setMetadata("height", h).setMetadata("format", "gray8");
      ctx.emitTake(0, out);
      out.dispose();
      pkt.dispose();
    },
  });

  // Gray8 [H, W, 1] -> RGBA8 [H, W, 4] Sobel edge detector (option: gain)
  lmflow.registerKernel("DemoSobelEdge", {
    getContract(c) {
      c.setInputType(0, "buffer");
      c.setOutputType(0, "buffer");
    },
    create() {
      let gain = 1.25;
      return {
        initialize(ctx) {
          gain = ctx.optionF64("gain", 1.25);
        },
        process(ctx) {
          const pkt = ctx.input(0);
          if (!pkt) return;
          const [h, w] = pkt.bufferShape;
          const src = pkt.viewBytes();
          const outBuf = WasmLinearBuffer.alloc([h, w, 4], DType.U8);
          const dst = outBuf.asUint8Array();

          for (let y = 1; y < h - 1; y++) {
            const up = (y - 1) * w;
            const mid = y * w;
            const dn = (y + 1) * w;
            for (let x = 1; x < w - 1; x++) {
              const gx =
                -src[up + x - 1] +
                src[up + x + 1] -
                2 * src[mid + x - 1] +
                2 * src[mid + x + 1] -
                src[dn + x - 1] +
                src[dn + x + 1];
              const gy =
                -src[up + x - 1] -
                2 * src[up + x] -
                src[up + x + 1] +
                src[dn + x - 1] +
                2 * src[dn + x] +
                src[dn + x + 1];
              const mag = Math.min(255, Math.trunc((Math.abs(gx) + Math.abs(gy)) * gain));
              const d = (mid + x) * 4;
              // Cyan-amber edge heatmap tint
              dst[d] = Math.min(255, Math.trunc(mag * 0.45));
              dst[d + 1] = Math.min(255, Math.trunc(mag * 0.92));
              dst[d + 2] = mag;
              dst[d + 3] = 255;
            }
          }
          for (let x = 0; x < w; x++) {
            dst[x * 4 + 3] = 255;
            dst[((h - 1) * w + x) * 4 + 3] = 255;
          }
          for (let y = 0; y < h; y++) {
            dst[y * w * 4 + 3] = 255;
            dst[(y * w + w - 1) * 4 + 3] = 255;
          }

          const out = outBuf.intoPacket(pkt.timestamp);
          out.setMetadata("width", w).setMetadata("height", h).setMetadata("format", "rgba8");
          ctx.counterAdd("frames_sobel", 1);
          ctx.emitTake(0, out);
          out.dispose();
          pkt.dispose();
        },
      };
    },
  });

  // Gray8 [H, W, 1] -> RGBA8 [H, W, 4] binary threshold mask (option: threshold)
  lmflow.registerKernel("DemoThreshold", {
    getContract(c) {
      c.setInputType(0, "buffer");
      c.setOutputType(0, "buffer");
    },
    create() {
      let threshold = 128;
      return {
        initialize(ctx) {
          threshold = Number(ctx.optionI64("threshold", 128n));
        },
        process(ctx) {
          const pkt = ctx.input(0);
          if (!pkt) return;
          const [h, w] = pkt.bufferShape;
          const src = pkt.viewBytes();
          const outBuf = WasmLinearBuffer.alloc([h, w, 4], DType.U8);
          const dst = outBuf.asUint8Array();
          const n = w * h;
          for (let i = 0; i < n; i++) {
            const on = src[i] >= threshold;
            const d = i * 4;
            dst[d] = on ? 245 : 15;
            dst[d + 1] = on ? 158 : 23;
            dst[d + 2] = on ? 11 : 42;
            dst[d + 3] = 255;
          }
          const out = outBuf.intoPacket(pkt.timestamp);
          out.setMetadata("width", w).setMetadata("height", h).setMetadata("format", "rgba8");
          ctx.emitTake(0, out);
          out.dispose();
          pkt.dispose();
        },
      };
    },
  });

  // In-place RGBA8 [H, W, 4] color invert demonstrating LMFlow CoW zero-copy mutation
  lmflow.registerKernel("DemoInvertInPlace", {
    getContract(c) {
      c.setInputType(0, "buffer");
      c.setOutputType(0, "buffer");
    },
    process(ctx) {
      const pkt = ctx.takeInput(0);
      if (!pkt) return;
      pkt.mutateInPlace((_view, { bytes }) => {
        for (let i = 0; i < bytes.length; i += 4) {
          bytes[i] = 255 - bytes[i];
          bytes[i + 1] = 255 - bytes[i + 1];
          bytes[i + 2] = 255 - bytes[i + 2];
        }
      });
      ctx.emitTake(0, pkt);
      pkt.dispose();
    },
  });
}

export const PRESET_GRAPHS = {
  sobel: `trace_capacity: 128
input_ports: [rgba]
output_ports: [out]
nodes:
  - name: gray
    kernel: DemoRgbaToGray
    input_ports: [rgba]
    output_ports: [gray_frame]
  - name: sobel
    kernel: DemoSobelEdge
    input_ports: [gray_frame]
    output_ports: [out]
    options:
      gain: 1.4
`,
  sobel_invert: `trace_capacity: 128
input_ports: [rgba]
output_ports: [out]
nodes:
  - name: gray
    kernel: DemoRgbaToGray
    input_ports: [rgba]
    output_ports: [gray_frame]
  - name: sobel
    kernel: DemoSobelEdge
    input_ports: [gray_frame]
    output_ports: [edges]
    options:
      gain: 1.4
  - name: invert
    kernel: DemoInvertInPlace
    input_ports: [edges]
    output_ports: [out]
`,
  threshold: `trace_capacity: 128
input_ports: [rgba]
output_ports: [out]
nodes:
  - name: gray
    kernel: DemoRgbaToGray
    input_ports: [rgba]
    output_ports: [gray_frame]
  - name: threshold
    kernel: DemoThreshold
    input_ports: [gray_frame]
    output_ports: [out]
    options:
      threshold: 120
`,
};
