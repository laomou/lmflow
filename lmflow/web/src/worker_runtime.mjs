import * as lmflow from "./index.mjs";
import { decodePacketInWorker, encodePacketForTransfer } from "./worker_protocol.mjs";

/**
 * Attach the LMFlow Worker RPC runtime to a message endpoint (`onMessage` / `postMessage`).
 * Works identically inside Browser Dedicated Web Workers and Node.js `worker_threads`.
 *
 * @param {{
 *   postMessage: (msg: any, transfer?: Transferable[]) => void,
 *   onMessage: (handler: (msg: any) => void) => void,
 * }} endpoint
 */
export function attachWorkerRuntime(endpoint) {
  let graph = null;
  const pollers = new Map();
  const subscribedPorts = new Set();

  function disposeGraph() {
    for (const poller of pollers.values()) {
      try {
        poller.dispose();
      } catch {
        // best-effort cleanup
      }
    }
    pollers.clear();
    subscribedPorts.clear();
    if (graph) {
      try {
        graph.close();
      } catch {
        // best-effort cleanup
      }
      graph = null;
    }
  }

  function requireGraph() {
    if (!graph) {
      throw new Error("No graph created in worker; call createGraph(yaml) first");
    }
    return graph;
  }

  function flushSubscribedPollers() {
    for (const port of subscribedPorts) {
      const poller = pollers.get(port);
      if (!poller) continue;
      while (true) {
        const pkt = poller.tryNext();
        if (!pkt) break;
        try {
          const { payload, transfer } = encodePacketForTransfer(pkt);
          endpoint.postMessage({ type: "output", port, packet: payload }, transfer);
        } finally {
          pkt.dispose();
        }
      }
    }
  }

  async function handleCommand(cmd, params) {
    switch (cmd) {
      case "init": {
        await lmflow.initLmflow(params?.wasm ? { wasm: params.wasm } : {});
        return {
          result: {
            abiVersion: lmflow.abiVersion(),
            sdkVersion: lmflow.sdkVersion(),
            registeredKernels: lmflow.registeredKernels(),
          },
        };
      }

      case "loadKernelModule": {
        const mod = await import(params.url);
        if (typeof mod.registerKernels === "function") {
          await mod.registerKernels(lmflow);
        } else if (typeof mod.default === "function") {
          await mod.default(lmflow);
        } else {
          throw new Error(
            `Kernel module "${params.url}" must export registerKernels(lmflow) or default(lmflow)`
          );
        }
        return { result: { registeredKernels: lmflow.registeredKernels() } };
      }

      case "registeredKernels": {
        return { result: lmflow.registeredKernels() };
      }

      case "preflightYaml": {
        return { result: lmflow.preflightYaml(params.yaml) };
      }

      case "createGraph": {
        disposeGraph();
        graph = lmflow.Graph.fromYaml(params.yaml, {
          autoDelegating: params.autoDelegating ?? true,
        });
        if (Array.isArray(params.subscribePorts)) {
          for (const port of params.subscribePorts) {
            const p = graph.addPoller(port, params.pollerOptions ?? {});
            pollers.set(port, p);
            subscribedPorts.add(port);
          }
        }
        return {
          result: {
            nodeNames: graph.nodeNames,
            inputPortNames: graph.inputPortNames,
            outputPortNames: graph.outputPortNames,
            executorNames: graph.executorNames,
          },
        };
      }

      case "subscribeOutput": {
        const g = requireGraph();
        if (!pollers.has(params.port)) {
          pollers.set(params.port, g.addPoller(params.port, params.options ?? {}));
        }
        subscribedPorts.add(params.port);
        return { result: true };
      }

      case "setSidePacket": {
        const g = requireGraph();
        const pkt = decodePacketInWorker(params.packet);
        try {
          g.setSidePacket(params.name, pkt);
        } finally {
          pkt.dispose();
        }
        return { result: true };
      }

      case "start": {
        requireGraph().start();
        return { result: true };
      }

      case "reset": {
        requireGraph().reset();
        return { result: true };
      }

      case "pause": {
        requireGraph().pause();
        return { result: true };
      }

      case "resume": {
        requireGraph().resume();
        return { result: true };
      }

      case "cancel": {
        requireGraph().cancel();
        return { result: true };
      }

      case "send": {
        const g = requireGraph();
        const pkt = decodePacketInWorker(params.packet);
        try {
          g.sendTake(params.port, pkt);
        } finally {
          pkt.dispose();
        }
        let steps = 0;
        if (params.autoPump !== false) {
          steps = g.pumpAll(params.maxSteps ?? 0);
          flushSubscribedPollers();
        }
        return { result: { steps } };
      }

      case "closeInput": {
        const g = requireGraph();
        g.closeInput(params.port);
        if (params.autoPump !== false) {
          const steps = g.pumpAll(params.maxSteps ?? 0);
          flushSubscribedPollers();
          return { result: { steps } };
        }
        return { result: { steps: 0 } };
      }

      case "closeAllInputs": {
        const g = requireGraph();
        g.closeAllInputs();
        if (params.autoPump !== false) {
          const steps = g.pumpAll(params.maxSteps ?? 0);
          flushSubscribedPollers();
          return { result: { steps } };
        }
        return { result: { steps: 0 } };
      }

      case "pumpSteps": {
        const g = requireGraph();
        const steps = g.pumpSteps(params.maxSteps ?? 64);
        flushSubscribedPollers();
        return { result: { steps } };
      }

      case "pumpAll": {
        const g = requireGraph();
        const steps = g.pumpAll(params.maxSteps ?? 0);
        flushSubscribedPollers();
        return { result: { steps } };
      }

      case "drainPoller": {
        const poller = pollers.get(params.port);
        if (!poller) {
          throw new Error(`No poller registered for port "${params.port}"`);
        }
        const packets = [];
        const transfer = [];
        while (true) {
          const pkt = poller.tryNext();
          if (!pkt) break;
          try {
            const encoded = encodePacketForTransfer(pkt);
            packets.push(encoded.payload);
            transfer.push(...encoded.transfer);
          } finally {
            pkt.dispose();
          }
        }
        return { result: packets, transfer };
      }

      case "allNodeStats": {
        return { result: requireGraph().allNodeStats() };
      }

      case "toDot": {
        return { result: requireGraph().toDot(params?.view ?? "diagnostics") };
      }

      case "toChromeTrace": {
        return { result: requireGraph().toChromeTrace() };
      }

      case "dump": {
        return { result: requireGraph().dump() };
      }

      case "state": {
        const g = requireGraph();
        return {
          result: {
            state: g.state,
            stateName: g.stateName,
            isPaused: g.isPaused,
            isIdle: g.isIdle,
            totalQueued: g.totalQueued,
            totalQueuedBytes: g.totalQueuedBytes,
            lastError: g.lastError,
          },
        };
      }

      case "closeGraph": {
        disposeGraph();
        return { result: true };
      }

      default:
        throw new Error(`Unknown worker command "${cmd}"`);
    }
  }

  endpoint.onMessage(async (msg) => {
    if (!msg || msg.type !== "req") return;
    const { id, cmd, params } = msg;
    try {
      const { result, transfer } = await handleCommand(cmd, params ?? {});
      endpoint.postMessage({ type: "res", id, ok: true, result }, transfer ?? []);
    } catch (err) {
      endpoint.postMessage({
        type: "res",
        id,
        ok: false,
        error: {
          message: err?.message ?? String(err),
          code: err?.code,
          stack: err?.stack,
        },
      });
    }
  });

  endpoint.postMessage({ type: "ready" });
}
