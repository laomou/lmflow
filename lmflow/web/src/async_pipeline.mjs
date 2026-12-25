import { DType, DTYPE_NAME } from "./constants.mjs";
import { Packet } from "./index.mjs";

const ORT_TYPE_TO_DTYPE = Object.freeze({
  uint8: DType.U8,
  int8: DType.I8,
  int16: DType.I16,
  int32: DType.I32,
  int64: DType.I64,
  float32: DType.F32,
  float64: DType.F64,
  uint16: DType.U16,
  float16: DType.F16,
});

function nowMs() {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now()
    : Date.now();
}

function disposePacketBag(bag) {
  if (!bag) return;
  if (typeof bag.dispose === "function") {
    bag.dispose();
    return;
  }
  if (Array.isArray(bag)) {
    for (const item of bag) disposePacketBag(item);
    return;
  }
  if (typeof bag === "object") {
    for (const val of Object.values(bag)) {
      if (val && typeof val._rawHandle === "function") {
        val.dispose();
      }
    }
  }
}

/**
 * Wrap a synchronous LMFlow WASM `Graph` as a stage inside an `AsyncStagePipeline`.
 *
 * Ideal for pairing fast Rust/WASM preprocessing & postprocessing graphs around async
 * WebGPU or ONNX Runtime Web inference stages.
 *
 * @param {object} config
 * @param {string} config.name
 * @param {import("./index.mjs").Graph} config.graph Already-started Graph instance
 * @param {Record<string, import("./index.mjs").Poller>} config.pollers Output port pollers
 * @param {string} [config.defaultInputPort] Default input port when a single Packet is passed
 * @param {string} [config.defaultOutputPort] Extract a single Packet if set; otherwise returns a port map
 * @param {boolean} [config.disposeInputs=true] Dispose input Packets after sending into the graph
 */
export function createGraphStage(config) {
  const {
    name,
    graph,
    pollers,
    defaultInputPort,
    defaultOutputPort,
    disposeInputs = true,
  } = config;
  const pollerEntries = Object.entries(pollers);

  return {
    name,
    async run(input) {
      const inputs =
        input && typeof input._rawHandle === "function"
          ? { [defaultInputPort ?? graph.inputPortNames[0]]: input }
          : input;

      for (const [port, pkt] of Object.entries(inputs)) {
        if (!pkt) continue;
        if (disposeInputs) {
          graph.sendTake(port, pkt);
          pkt.dispose();
        } else {
          graph.send(port, pkt);
        }
      }

      graph.pumpAll();

      const outMap = {};
      for (const [port, poller] of pollerEntries) {
        const drained = poller.drain();
        if (drained.length === 1) {
          outMap[port] = drained[0];
        } else if (drained.length > 1) {
          outMap[port] = drained;
        }
      }

      if (defaultOutputPort) {
        return outMap[defaultOutputPort] ?? null;
      }
      return outMap;
    },
  };
}

/**
 * Create an ONNX Runtime Web (`onnxruntime-web`) async inference stage without bundling ORT.
 *
 * Converts incoming LMFlow BUFFER `Packet`s directly from WASM linear memory into `ort.Tensor`
 * feeds, executes `await session.run(feeds)`, and wraps output tensors back into 8-byte-aligned
 * LMFlow BUFFER `Packet`s (preserving timestamp and forwarding metadata if requested).
 *
 * @param {object} config
 * @param {string} [config.name="onnx-inference"]
 * @param {{ run: (feeds: Record<string, any>) => Promise<Record<string, any>> }} config.session
 * @param {{ Tensor: new (type: string, data: ArrayBufferView, dims: number[]) => any }} config.ort
 * @param {Record<string, string>} [config.inputMap] Map of stage input key -> ONNX model input name
 * @param {Record<string, string>} [config.outputMap] Map of ONNX model output name -> stage output key
 * @param {string} [config.singleInputName] Shorthand when stage receives a single Packet
 * @param {string} [config.singleOutputName] Shorthand when stage returns a single Packet
 * @param {boolean} [config.copyInput=true] Copy WASM linear view before creating ort.Tensor (set false only if memory will not grow during session.run)
 * @param {boolean} [config.disposeInputs=true]
 */
export function createOnnxStage(config) {
  const {
    name = "onnx-inference",
    session,
    ort,
    inputMap,
    outputMap,
    singleInputName,
    singleOutputName,
    copyInput = true,
    disposeInputs = true,
  } = config;

  if (!session || typeof session.run !== "function") {
    throw new TypeError("createOnnxStage requires an ONNX Runtime session with an async run(feeds) method");
  }
  if (!ort || typeof ort.Tensor !== "function") {
    throw new TypeError("createOnnxStage requires `ort` exporting `Tensor`");
  }

  return {
    name,
    async run(input) {
      const feeds = {};
      const createdTensors = [];
      let carriedTs;

      const entries =
        input && typeof input._rawHandle === "function"
          ? [[singleInputName ?? Object.values(inputMap ?? {})[0] ?? "input", input]]
          : Object.entries(input).map(([k, pkt]) => [inputMap?.[k] ?? k, pkt]);

      try {
        for (const [ortName, pkt] of entries) {
          if (!pkt) continue;
          if (carriedTs === undefined) carriedTs = pkt.timestamp;
          const dtype = pkt.bufferDtype;
          const ortType = DTYPE_NAME[dtype];
          if (!ortType) {
            throw new TypeError(`Packet for ONNX input "${ortName}" must be a typed BUFFER packet (got ${pkt.typeName})`);
          }
          const linearView = pkt.viewTypedArray();
          const data = copyInput ? linearView.slice() : linearView;
          const tensor = new ort.Tensor(ortType, data, pkt.bufferShape);
          feeds[ortName] = tensor;
          createdTensors.push(tensor);
        }

        const results = await session.run(feeds);
        const outPackets = {};

        for (const [ortOutName, tensor] of Object.entries(results)) {
          const stageKey = outputMap ? outputMap[ortOutName] : ortOutName;
          if (outputMap && !stageKey) continue;
          const dtype = ORT_TYPE_TO_DTYPE[tensor.type] ?? DType.F32;
          const rawData =
            typeof tensor.getData === "function" ? await tensor.getData() : tensor.data;
          const dims = Array.from(tensor.dims ?? [rawData.length]);
          const outPkt = Packet.allocBuffer(
            dims,
            dtype,
            (_, linearBuf) => {
              linearBuf.writeFrom(rawData);
            },
            carriedTs
          );
          outPackets[stageKey] = outPkt;
          if (typeof tensor.dispose === "function") {
            tensor.dispose();
          }
        }

        if (singleOutputName) {
          return outPackets[singleOutputName] ?? Object.values(outPackets)[0] ?? null;
        }
        return outPackets;
      } finally {
        for (const t of createdTensors) {
          if (typeof t.dispose === "function") t.dispose();
        }
        if (disposeInputs) {
          disposePacketBag(input);
        }
      }
    },
  };
}

/**
 * Create a WebGPU async compute stage bridging LMFlow WASM linear-memory `Packet`s with a
 * `GPUDevice`.
 *
 * Passes a helper `uploadPacket(packet, gpuBuffer, bufferOffset?)` that uploads straight from
 * WASM linear memory via `device.queue.writeBuffer(gpuBuffer, offset, viewBytes)` without an
 * intermediate JS heap copy, plus `allocOutputPacket(shape, dtype, arrayBuffer, ts?)`.
 *
 * @param {object} config
 * @param {string} [config.name="webgpu-compute"]
 * @param {GPUDevice} config.device
 * @param {(input: any, gpu: { device: GPUDevice, uploadPacket: Function, createPacketFromBuffer: Function }) => Promise<any>} config.run
 * @param {boolean} [config.disposeInputs=true]
 */
export function createWebGpuStage(config) {
  const { name = "webgpu-compute", device, run, disposeInputs = true } = config;
  if (!device || !device.queue || typeof device.queue.writeBuffer !== "function") {
    throw new TypeError("createWebGpuStage requires a WebGPU GPUDevice with queue.writeBuffer()");
  }
  if (typeof run !== "function") {
    throw new TypeError("createWebGpuStage requires an async run(input, gpu) function");
  }

  const gpuHelpers = {
    device,
    uploadPacket(packet, gpuBuffer, bufferOffset = 0) {
      const linearBytes = packet.viewBytes();
      device.queue.writeBuffer(gpuBuffer, bufferOffset, linearBytes);
      return linearBytes.byteLength;
    },
    createPacketFromBuffer(shape, dtype, arrayBufferOrView, timestamp) {
      const src =
        arrayBufferOrView instanceof ArrayBuffer
          ? new Uint8Array(arrayBufferOrView)
          : new Uint8Array(
              arrayBufferOrView.buffer,
              arrayBufferOrView.byteOffset,
              arrayBufferOrView.byteLength
            );
      return Packet.allocBuffer(
        shape,
        dtype,
        (_, linearBuf) => {
          linearBuf.writeFrom(src);
        },
        timestamp
      );
    },
  };

  return {
    name,
    async run(input) {
      try {
        return await run(input, gpuHelpers);
      } finally {
        if (disposeInputs) {
          disposePacketBag(input);
        }
      }
    },
  };
}

/**
 * Async stage pipeline composing synchronous LMFlow WASM graphs with asynchronous browser stages
 * (ONNX Runtime Web, WebGPU compute shaders, Web Workers, or custom async functions).
 *
 * Provides bounded concurrency (`maxInFlight`), optional latest-frame drop backpressure
 * (`dropPolicy: "drop_newest" | "queue"`), and per-stage latency telemetry.
 */
export class AsyncStagePipeline {
  #stages;
  #maxInFlight;
  #dropPolicy;
  #inFlight = 0;
  #waiters = [];
  #metrics;
  #dropped = 0;

  constructor(stages, options = {}) {
    if (!Array.isArray(stages) || stages.length === 0) {
      throw new TypeError("AsyncStagePipeline requires a non-empty array of stages");
    }
    this.#stages = stages.map((s, idx) =>
      typeof s === "function" ? { name: s.name || `stage_${idx}`, run: s } : s
    );
    this.#maxInFlight = Math.max(1, options.maxInFlight ?? 1);
    this.#dropPolicy = options.dropPolicy ?? "queue";
    this.#metrics = this.#stages.map((s) => ({
      name: s.name,
      calls: 0,
      errors: 0,
      totalMs: 0,
      maxMs: 0,
    }));
  }

  get inFlight() {
    return this.#inFlight;
  }

  get droppedCount() {
    return this.#dropped;
  }

  stageMetrics() {
    return this.#metrics.map((m) => ({
      ...m,
      avgMs: m.calls > 0 ? m.totalMs / m.calls : 0,
    }));
  }

  async #acquireSlot() {
    if (this.#inFlight < this.#maxInFlight) {
      this.#inFlight += 1;
      return true;
    }
    if (this.#dropPolicy === "drop_newest") {
      this.#dropped += 1;
      return false;
    }
    await new Promise((resolve) => this.#waiters.push(resolve));
    this.#inFlight += 1;
    return true;
  }

  #releaseSlot() {
    this.#inFlight -= 1;
    const next = this.#waiters.shift();
    if (next) next();
  }

  /**
   * Push one item/frame through all stages in sequence.
   * Returns `{ dropped: true, output: null }` if dropped by `drop_newest` backpressure.
   */
  async process(input) {
    const acquired = await this.#acquireSlot();
    if (!acquired) {
      return { dropped: true, output: null };
    }

    try {
      let current = input;
      for (let i = 0; i < this.#stages.length; i++) {
        const stage = this.#stages[i];
        const metric = this.#metrics[i];
        const t0 = nowMs();
        try {
          current = await stage.run(current);
        } catch (err) {
          metric.errors += 1;
          throw err;
        } finally {
          const dt = nowMs() - t0;
          metric.calls += 1;
          metric.totalMs += dt;
          if (dt > metric.maxMs) metric.maxMs = dt;
        }
        if (current === null || current === undefined) {
          return { dropped: false, output: null };
        }
      }
      return { dropped: false, output: current };
    } finally {
      this.#releaseSlot();
    }
  }
}
