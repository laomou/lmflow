import { encodeInputDescriptor } from "./worker_protocol.mjs";

export { DType, State, TypeId } from "./constants.mjs";

/**
 * Main-thread async client that drives an LMFlow WASM Graph inside a dedicated Web Worker
 * (Browser) or `worker_threads.Worker` (Node.js) so the UI thread stays completely responsive.
 *
 * Supports bidirectional Transferable ArrayBuffer transport for zero-copy frame/tensor transfer.
 */
export class WorkerGraphClient {
  #worker;
  #nextId = 1;
  #pending = new Map();
  #outputListeners = new Map();
  #readyPromise;
  #terminated = false;

  /**
   * @param {Worker | import("node:worker_threads").Worker} worker
   */
  constructor(worker) {
    this.#worker = worker;
    let resolveReady;
    let rejectReady;
    this.#readyPromise = new Promise((resolve, reject) => {
      resolveReady = resolve;
      rejectReady = reject;
    });

    const onMessage = (rawMsg) => {
      const msg = rawMsg && typeof rawMsg === "object" && "data" in rawMsg && rawMsg.type === "message"
        ? rawMsg.data
        : rawMsg;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "ready") {
        resolveReady();
        return;
      }
      if (msg.type === "output") {
        const set = this.#outputListeners.get(msg.port);
        if (set) {
          for (const listener of set) {
            listener(msg.packet, msg.port);
          }
        }
        return;
      }
      if (msg.type === "res") {
        const entry = this.#pending.get(msg.id);
        if (!entry) return;
        this.#pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve(msg.result);
        } else {
          const err = new Error(msg.error?.message ?? "Worker error");
          if (msg.error?.code !== undefined) err.code = msg.error.code;
          entry.reject(err);
        }
      }
    };

    const onError = (err) => {
      const error = err instanceof Error ? err : new Error(err?.message ?? "Worker crashed");
      rejectReady(error);
      for (const entry of this.#pending.values()) {
        entry.reject(error);
      }
      this.#pending.clear();
    };

    if (typeof worker.addEventListener === "function") {
      worker.addEventListener("message", onMessage);
      worker.addEventListener("error", onError);
    } else if (typeof worker.on === "function") {
      worker.on("message", onMessage);
      worker.on("error", onError);
      worker.on("exit", (code) => {
        if (code !== 0 && !this.#terminated) {
          onError(new Error(`Worker exited unexpectedly with code ${code}`));
        }
      });
    } else {
      throw new TypeError("Unsupported worker object: expected Browser Worker or Node worker_threads.Worker");
    }
  }

  /**
   * Create a `WorkerGraphClient` backed by the built-in `worker_entry.mjs` in either a Browser
   * or Node.js runtime.
   *
   * @param {object} [options]
   * @param {string | URL} [options.entryUrl] Custom worker entry URL (defaults to bundled worker_entry.mjs)
   * @param {string | URL | ArrayBuffer | Uint8Array} [options.wasm] Optional WASM binary override
   */
  static async create(options = {}) {
    const entryUrl = options.entryUrl ?? new URL("./worker_entry.mjs", import.meta.url);
    let worker;
    if (typeof Worker === "function") {
      worker = new Worker(entryUrl, { type: "module" });
    } else {
      const { Worker: NodeWorker } = await import("node:worker_threads");
      worker = new NodeWorker(entryUrl);
    }
    const client = new WorkerGraphClient(worker);
    await client.init(options.wasm ? { wasm: options.wasm } : {});
    return client;
  }

  async #call(cmd, params = {}, transfer = []) {
    if (this.#terminated) {
      throw new Error("WorkerGraphClient has been terminated");
    }
    await this.#readyPromise;
    const id = this.#nextId++;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
      const msg = { type: "req", id, cmd, params };
      if (transfer.length > 0) {
        this.#worker.postMessage(msg, transfer);
      } else {
        this.#worker.postMessage(msg);
      }
    });
  }

  init(options = {}) {
    return this.#call("init", options);
  }

  /**
   * Dynamically import an ES module inside the Worker that registers custom JS kernels
   * via `export function registerKernels(lmflow)`.
   */
  loadKernelModule(moduleUrl) {
    return this.#call("loadKernelModule", { url: String(moduleUrl) });
  }

  registeredKernels() {
    return this.#call("registeredKernels");
  }

  preflightYaml(yaml) {
    return this.#call("preflightYaml", { yaml });
  }

  createGraph(yaml, options = {}) {
    return this.#call("createGraph", {
      yaml,
      autoDelegating: options.autoDelegating ?? true,
      subscribePorts: options.subscribePorts ?? [],
      pollerOptions: options.pollerOptions ?? {},
    });
  }

  subscribeOutput(port, options = {}) {
    return this.#call("subscribeOutput", { port, options });
  }

  /**
   * Register a push listener for output packets emitted from `port` inside the Worker.
   * Returns an unsubscribe function.
   */
  onOutput(port, listener) {
    let set = this.#outputListeners.get(port);
    if (!set) {
      set = new Set();
      this.#outputListeners.set(port, set);
    }
    set.add(listener);
    return () => {
      set.delete(listener);
      if (set.size === 0) this.#outputListeners.delete(port);
    };
  }

  setSidePacket(name, packetOrDesc, options = {}) {
    const { payload, transfer } = encodeInputDescriptor(packetOrDesc, options);
    return this.#call("setSidePacket", { name, packet: payload }, transfer);
  }

  start() {
    return this.#call("start");
  }

  reset() {
    return this.#call("reset");
  }

  pause() {
    return this.#call("pause");
  }

  resume() {
    return this.#call("resume");
  }

  cancel() {
    return this.#call("cancel");
  }

  /**
   * Send a Packet or descriptor to an input port inside the Worker.
   *
   * Pass `{ transfer: true }` with a buffer/bytes descriptor to transfer ownership of the
   * underlying ArrayBuffer with zero copy.
   */
  send(port, packetOrDesc, options = {}) {
    const { payload, transfer } = encodeInputDescriptor(packetOrDesc, {
      transfer: options.transfer ?? false,
    });
    return this.#call(
      "send",
      {
        port,
        packet: payload,
        autoPump: options.autoPump ?? true,
        maxSteps: options.maxSteps ?? 0,
      },
      transfer
    );
  }

  closeInput(port, options = {}) {
    return this.#call("closeInput", {
      port,
      autoPump: options.autoPump ?? true,
      maxSteps: options.maxSteps ?? 0,
    });
  }

  closeAllInputs(options = {}) {
    return this.#call("closeAllInputs", {
      autoPump: options.autoPump ?? true,
      maxSteps: options.maxSteps ?? 0,
    });
  }

  pumpSteps(maxSteps = 64) {
    return this.#call("pumpSteps", { maxSteps });
  }

  pumpAll(maxSteps = 0) {
    return this.#call("pumpAll", { maxSteps });
  }

  drainPoller(port) {
    return this.#call("drainPoller", { port });
  }

  allNodeStats() {
    return this.#call("allNodeStats");
  }

  toDot(view = "diagnostics") {
    return this.#call("toDot", { view });
  }

  toChromeTrace() {
    return this.#call("toChromeTrace");
  }

  dump() {
    return this.#call("dump");
  }

  state() {
    return this.#call("state");
  }

  closeGraph() {
    return this.#call("closeGraph");
  }

  async terminate() {
    if (this.#terminated) return;
    try {
      await this.closeGraph();
    } catch {
      // ignore if worker already closed or uninitialized
    }
    this.#terminated = true;
    await this.#worker.terminate();
  }
}
