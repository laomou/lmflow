import { attachWorkerRuntime } from "./worker_runtime.mjs";

/**
 * Universal Worker entry point supporting both:
 * 1. Browser Dedicated Web Worker (`new Worker(url, { type: "module" })`)
 * 2. Node.js `worker_threads` (`new Worker(fileUrl)`)
 */
async function boot() {
  if (typeof self !== "undefined" && typeof self.postMessage === "function") {
    attachWorkerRuntime({
      postMessage(msg, transfer) {
        self.postMessage(msg, transfer && transfer.length > 0 ? transfer : undefined);
      },
      onMessage(handler) {
        self.addEventListener("message", (event) => handler(event.data));
      },
    });
    return;
  }

  const { parentPort } = await import("node:worker_threads");
  if (!parentPort) {
    throw new Error("worker_entry.mjs must be launched inside a Web Worker or Node worker_threads");
  }
  attachWorkerRuntime({
    postMessage(msg, transfer) {
      parentPort.postMessage(msg, transfer && transfer.length > 0 ? transfer : undefined);
    },
    onMessage(handler) {
      parentPort.on("message", handler);
    },
  });
}

boot();
