"""Tests for sticky_inputs, Batch max_wait_ms, and cooperative continue_streaming."""

from __future__ import annotations

import time
import unittest

import lmflow

TYPE_STR = 5


@lmflow.kernel("PyStickyPrompt")
class PyStickyPrompt(lmflow.Kernel):
    @staticmethod
    def get_contract(c: lmflow.Contract) -> None:
        c.input_set_type(0, TYPE_STR)
        c.input_set_type(1, TYPE_STR)
        c.output_set_type(0, TYPE_STR)

    def process(self, ctx: lmflow.Context) -> None:
        parts = [ctx.input_at(0, k).as_str() or "" for k in range(ctx.input_count(0))]
        scene = "none" if ctx.input_is_empty(1) else (ctx.input(1).as_str() or "")
        ctx.emit(0, lmflow.Packet.from_str(f"[{scene}] {' '.join(parts)}", ctx.input_timestamp))


@lmflow.kernel("PyTokenStream")
class PyTokenStream(lmflow.Kernel):
    @staticmethod
    def get_contract(c: lmflow.Contract) -> None:
        c.input_set_type(0, TYPE_STR)
        c.output_set_type(0, TYPE_STR)

    def initialize(self, ctx: lmflow.Context) -> None:
        self._tokens = ctx.option_int("tokens", 3)
        self._last_ts: int | None = None

    def begin_run(self, ctx: lmflow.Context) -> None:
        self._last_ts = None

    def process(self, ctx: lmflow.Context) -> None:
        step = ctx.continuation_step()
        prompt = ctx.input(0).as_str() or ""
        req_ts = ctx.input_timestamp
        out_ts = req_ts if self._last_ts is None else max(req_ts, self._last_ts + 1)
        self._last_ts = out_ts
        ctx.emit(0, lmflow.Packet.from_str(f"{prompt}#t{step}", out_ts))
        if step + 1 < self._tokens:
            ctx.continue_streaming()


@lmflow.kernel("PyLeakedCtx")
class PyLeakedCtx(lmflow.Kernel):
    leaked_ctx: lmflow.Context | None = None

    @staticmethod
    def get_contract(c: lmflow.Contract) -> None:
        c.input_set_any(0)
        c.output_set_any(0)

    def process(self, ctx: lmflow.Context) -> None:
        PyLeakedCtx.leaked_ctx = ctx
        ctx.forward(0, 0)


class SchedulerTest(unittest.TestCase):
    def test_python_kernel_runner_continue_streaming(self) -> None:
        runner = lmflow.KernelRunner(
            "PyTokenStream", input_ports=1, output_ports=1, options={"tokens": 3}
        )
        runner.initialize()
        runner.begin_run()
        self.assertFalse(runner.wants_continue())
        with self.assertRaises(RuntimeError):
            runner.continue_process()

        runner.add_input(0, lmflow.Packet.from_str("hi", 10))
        runner.process(10)
        pkt0 = runner.try_next(0)
        self.assertIsNotNone(pkt0)
        assert pkt0 is not None
        tokens = [pkt0.as_str()]
        while runner.wants_continue():
            runner.continue_process()
            pkt = runner.try_next(0)
            self.assertIsNotNone(pkt)
            assert pkt is not None
            tokens.append(pkt.as_str())

        self.assertEqual(tokens, ["hi#t0", "hi#t1", "hi#t2"])
        with self.assertRaises(RuntimeError):
            runner.continue_process()
        runner.end_run()
        runner.shutdown()

    def test_python_context_lifetime_guard_for_continuation_methods(self) -> None:
        PyLeakedCtx.leaked_ctx = None
        runner = lmflow.KernelRunner("PyLeakedCtx", input_ports=1, output_ports=1)
        runner.initialize()
        runner.begin_run()
        runner.add_input(0, lmflow.Packet.from_int(1, 1))
        runner.process(1)
        runner.end_run()
        runner.shutdown()

        self.assertIsNotNone(PyLeakedCtx.leaked_ctx)
        assert PyLeakedCtx.leaked_ctx is not None
        with self.assertRaisesRegex(ValueError, "only valid during its kernel callback"):
            PyLeakedCtx.leaked_ctx.continue_streaming()
        with self.assertRaisesRegex(ValueError, "only valid during its kernel callback"):
            PyLeakedCtx.leaked_ctx.continuation_step()

    def test_python_multimodal_sticky_batch_max_wait_and_continue_streaming(self) -> None:
        yaml = """
executors:
  - name: pool
    type: ThreadPoolExecutor
    num_threads: 2
input_ports: [audio, scene]
output_ports: [tokens]
nodes:
  - name: prompt
    kernel: PyStickyPrompt
    executor: pool
    input_ports: [audio, scene]
    output_ports: [p]
    sticky_inputs:
      - port: scene
        require_initial: true
    input_policy: { type: batch, capacity: 4, max_wait_ms: 40 }
  - name: llm
    kernel: PyTokenStream
    executor: pool
    input_ports: [p]
    output_ports: [tokens]
    options: { tokens: 2 }
"""
        g = lmflow.Graph.from_yaml(yaml)
        poller = g.add_poller("tokens")
        g.start()
        g.input("scene").send(lmflow.Packet.from_str("desk", 0))
        t0 = time.monotonic()
        g.input("audio").send(lmflow.Packet.from_str("hello", 1))
        g.input("audio").send(lmflow.Packet.from_str("world", 2))

        tok0 = poller.next()
        tok1 = poller.next()
        elapsed = time.monotonic() - t0
        self.assertIsNotNone(tok0)
        self.assertIsNotNone(tok1)
        assert tok0 is not None and tok1 is not None
        self.assertEqual(tok0.as_str(), "[desk] hello world#t0")
        self.assertEqual(tok1.as_str(), "[desk] hello world#t1")
        self.assertGreater(tok1.timestamp, tok0.timestamp)
        self.assertLess(elapsed, 2.0)

        g.close_all_inputs()
        self.assertIsNone(poller.next())
        g.wait_done()


if __name__ == "__main__":
    unittest.main()
