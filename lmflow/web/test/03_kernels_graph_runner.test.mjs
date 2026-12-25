import test from "node:test";
import assert from "node:assert/strict";
import {
  Graph,
  KernelRunner,
  LogLevel,
  Packet,
  State,
  TerminationKind,
  initLmflow,
  registerKernel,
  registeredKernels,
  setLogCallback,
} from "../src/index.mjs";

test("Class kernel with Contract, side packet, options, lifecycle hooks, reset, and hot-replace", async () => {
  await initLmflow();

  const events = [];

  class StatefulAdder {
    static getContract(c) {
      c.setInputType(0, "i64");
      c.setOutputType(0, "i64");
      c.requireSidePacket("bias");
    }
    constructor() {
      this.step = 0n;
      this.runCount = 0;
    }
    initialize(ctx) {
      this.step = ctx.optionI64("step", 1n);
      events.push(`init:${ctx.nodeName}`);
    }
    beginRun(ctx) {
      this.runCount += 1;
      events.push(`beginRun:${this.runCount}:${ctx.nodeName}`);
    }
    process(ctx) {
      const inp = ctx.input(0);
      const bias = ctx.sidePacket("bias");
      const val = inp.asI64() + bias.asI64() + this.step * BigInt(this.runCount);
      ctx.counterAdd("items_processed", 1);
      ctx.log(LogLevel.INFO, `computed ${val}`);
      const out = Packet.i64(val, inp.timestamp);
      ctx.emitTake(0, out);
      out.dispose();
      bias.dispose();
      inp.dispose();
    }
    endRun(_ctx, kind) {
      events.push(`endRun:${kind}`);
    }
    shutdown() {
      events.push("shutdown");
    }
  }

  registerKernel("StatefulAdder", StatefulAdder);
  assert.ok(registeredKernels().includes("StatefulAdder"));

  const yaml = `
trace_capacity: 64
input_ports: [a]
output_ports: [b]
nodes:
  - name: adder
    kernel: StatefulAdder
    input_ports: [a]
    output_ports: [b]
    options:
      step: 10
`;

  const logs = [];
  setLogCallback((lvl, msg) => logs.push({ lvl, msg }));

  const graph = Graph.fromYaml(yaml);
  const poller = graph.addPoller("b");
  const observed = [];
  graph.observe("b", (pkt) => {
    observed.push(pkt.asI64());
    pkt.dispose();
  });

  const biasPkt = Packet.i64(100n);
  graph.setSidePacket("bias", biasPkt);
  biasPkt.dispose();

  graph.start();
  assert.equal(graph.state, State.RUNNING);

  // Run 1: 5 + 100 + 10*1 = 115
  const p1 = Packet.i64(5n, 1n);
  graph.send("a", p1);
  p1.dispose();
  graph.pumpAll();
  const out1 = poller.tryNext();
  assert.equal(out1.asI64(), 115n);
  out1.dispose();
  assert.equal(graph.counterValue("items_processed"), 1n);

  // Finish Run 1 cleanly to Terminated so reset() can preserve initialize() and start Run 2
  graph.closeAllInputs();
  graph.pumpAll();
  assert.equal(graph.state, State.TERMINATED);

  // Reset and Run 2: 5 + 100 + 10*2 = 125 (re-runs beginRun without re-running initialize)
  graph.reset();
  assert.equal(graph.state, State.INITIALIZED);
  graph.start();
  assert.equal(graph.state, State.RUNNING);

  const p2 = Packet.i64(5n, 2n);
  graph.send("a", p2);
  p2.dispose();
  graph.pumpAll();
  const out2 = poller.tryNext();
  assert.equal(out2.asI64(), 125n);
  out2.dispose();

  assert.deepEqual(observed, [115n, 125n]);
  assert.equal(graph.counterValue("items_processed"), 1n);
  assert.ok(logs.some((l) => l.msg.includes("computed 115")));

  const stats = graph.allNodeStats();
  assert.equal(stats.length, 1);
  assert.equal(stats[0].nodeName, "adder");
  assert.equal(stats[0].processed, 1);

  const dot = graph.toDot("diagnostics");
  assert.ok(dot.includes("digraph"));
  const trace = JSON.parse(graph.toChromeTrace());
  assert.ok(Array.isArray(trace.traceEvents));
  assert.ok(graph.dump().includes("adder"));

  graph.closeAllInputs();
  graph.pumpAll();
  assert.equal(graph.state, State.TERMINATED);
  poller.dispose();
  graph.close();
  setLogCallback(null);

  assert.deepEqual(events, [
    "init:adder",
    "beginRun:1:adder",
    `endRun:${TerminationKind.NORMAL}`,
    "beginRun:2:adder",
    `endRun:${TerminationKind.NORMAL}`,
    "shutdown",
  ]);

  // Verify hot-replace works for JS kernels
  registerKernel("StatefulAdder", (ctx) => {
    const inp = ctx.input(0);
    const out = Packet.i64(inp.asI64() * 999n, inp.timestamp);
    ctx.emitTake(0, out);
    out.dispose();
    inp.dispose();
  });
  const runner = new KernelRunner("StatefulAdder", 1, 1).initialize().beginRun();
  const rIn = Packet.i64(2n, 10n);
  runner.addInput(0, rIn);
  rIn.dispose();
  runner.process(10n);
  const rOut = runner.tryOutput(0);
  assert.equal(rOut.asI64(), 1998n);
  rOut.dispose();
  runner.endRun();
  const cleanup = runner.shutdown();
  assert.deepEqual(cleanup.failures, []);
  runner.dispose();
});

test("Contract type mismatch is rejected and escaped Context handles cannot dangle", async () => {
  await initLmflow();

  registerKernel("ProduceI64", {
    getContract(c) {
      c.setInputType(0, "i64");
      c.setOutputType(0, "i64");
    },
    process(ctx) {
      ctx.forward(0, 0);
    },
  });

  registerKernel("ExpectString", {
    getContract(c) {
      c.setInputType(0, "string");
      c.setOutputType(0, "string");
    },
    process(ctx) {
      ctx.forward(0, 0);
    },
  });

  assert.throws(
    () =>
      Graph.fromYaml(`
input_ports: [x]
output_ports: [y]
nodes:
  - name: a
    kernel: ProduceI64
    input_ports: [x]
    output_ports: [mid]
  - name: b
    kernel: ExpectString
    input_ports: [mid]
    output_ports: [y]
`),
    /type|contract|mismatch/i
  );

  // Scoped Context safety guard: using a leaked Context outside process() must throw
  let leakedCtx = null;
  registerKernel("LeakCtx", (ctx) => {
    leakedCtx = ctx;
    ctx.forward(0, 0);
  });
  const runner = new KernelRunner("LeakCtx", 1, 1).initialize().beginRun();
  const p = Packet.i64(7n, 1n);
  runner.addInput(0, p);
  p.dispose();
  runner.process(1n);
  assert.ok(leakedCtx);
  assert.throws(() => leakedCtx.nodeName, /only valid during|expired|outside/i);
  runner.tryOutput(0)?.dispose();
  runner.endRun();
  runner.shutdown();
  runner.dispose();
});

test("Native type: route conditional metadata routing + pause/resume + poller latest overflow", async () => {
  await initLmflow();

  const yaml = `
input_ports: [in]
output_ports: [high, low]
nodes:
  - name: router
    type: route
    input_ports: [in]
    output_ports: [high, low]
    routes:
      - to: high
        when:
          metadata: priority
          op: gte
          value: 5
      - to: low
        default: true
`;

  const graph = Graph.fromYaml(yaml);
  const pHigh = graph.addPoller("high", { capacity: 1, overflow: "latest" });
  const pLow = graph.addPoller("low");
  graph.start();

  // Pause prevents execution until resume
  graph.pause();
  assert.equal(graph.isPaused, true);

  for (const [val, prio, ts] of [
    [10, 8, 1],
    [20, 2, 2],
    [30, 9, 3],
  ]) {
    const pkt = Packet.i64(val, ts).setMetadata("priority", prio);
    graph.sendTake("in", pkt);
    pkt.dispose();
  }

  graph.resume();
  assert.equal(graph.isPaused, false);
  graph.pumpAll();

  // Capacity 1 + overflow: latest keeps only the latest high-priority packet (30)
  const highs = pHigh.drain();
  const lows = pLow.drain();
  assert.deepEqual(
    highs.map((p) => p.asI64()),
    [30n]
  );
  assert.deepEqual(
    lows.map((p) => p.asI64()),
    [20n]
  );

  for (const p of [...highs, ...lows]) p.dispose();
  pHigh.dispose();
  pLow.dispose();
  graph.close();
});
