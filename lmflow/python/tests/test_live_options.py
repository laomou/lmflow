#!/usr/bin/env python3
"""Tests for zero-downtime runtime control plane (live node option updates) in Python."""

from __future__ import annotations

import json
import unittest

import numpy as np

import lmflow


@lmflow.kernel("PyLiveThreshold")
class PyLiveThreshold(lmflow.Kernel):
    @staticmethod
    def get_contract(c):
        c.input_set_any(0)
        c.output_set_any(0)

    def _load(self, cc):
        thr = cc.option_float("threshold", 0.5)
        scale = cc.option_int("scale", 1)
        if thr < 0.0 or thr > 1.0:
            raise ValueError("threshold must be in [0.0, 1.0]")
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.threshold = thr
        self.scale = scale

    def begin_run(self, cc):
        self._load(cc)

    def on_options_updated(self, cc):
        self._load(cc)

    def process(self, cc):
        score = cc.input(0).as_float()
        assert score is not None
        hit = 1 if score >= self.threshold else 0
        # Pack (hit, scale, version) cleanly into one I64: hit*10000 + scale*100 + version
        packed = hit * 10000 + self.scale * 100 + cc.options_version()
        cc.emit(0, lmflow.Packet.from_int(packed, cc.input_timestamp))


class LiveOptionsTest(unittest.TestCase):
    def test_python_kernel_live_merge_replace_scheduled_and_rollback(self) -> None:
        yaml = """
input_ports: [score]
output_ports: [out]
nodes:
  - name: det
    kernel: PyLiveThreshold
    input_ports: [score]
    output_ports: [out]
    options:
      threshold: 0.5
      scale: 2
"""
        g = lmflow.Graph.from_yaml(yaml)
        inp = g.input("score")
        poller = g.add_poller("out")
        g.start()

        # Before updates: version 0, threshold=0.5, scale=2
        self.assertEqual(g.node_options_version("det"), 0)
        self.assertEqual(json.loads(g.node_options_json("det")), {"threshold": 0.5, "scale": 2})

        inp.send(lmflow.Packet.from_float(0.6, 1))
        p1 = poller.next(timeout=2.0)
        self.assertIsNotNone(p1)
        self.assertEqual(p1.as_int(), 1 * 10000 + 2 * 100 + 0)

        # Scheduled merge patch effective at ts=3: raise threshold to 0.8 (keeps scale=2)
        v1 = g.update_node_options("det", {"threshold": 0.8}, effective_ts=3)
        self.assertEqual(v1, 1)

        # ts=2 must still see v0 (threshold=0.5 -> hit=1)
        inp.send(lmflow.Packet.from_float(0.6, 2))
        p2 = poller.next(timeout=2.0)
        self.assertEqual(p2.as_int(), 1 * 10000 + 2 * 100 + 0)

        # ts=3 activates v1 (threshold=0.8 -> hit=0, scale=2, v1)
        inp.send(lmflow.Packet.from_float(0.6, 3))
        p3 = poller.next(timeout=2.0)
        self.assertEqual(p3.as_int(), 0 * 10000 + 2 * 100 + 1)
        self.assertEqual(g.node_options_version("det"), 1)
        self.assertAlmostEqual(json.loads(g.node_options_json("det"))["threshold"], 0.8)

        # Invalid update (threshold=9.9) is accepted into queue, rejected by hook,
        # rolled back to v1, and frame at ts=4 is still processed without drop!
        v2 = g.update_node_options("det", {"threshold": 9.9})
        self.assertEqual(v2, 2)
        inp.send(lmflow.Packet.from_float(0.6, 4))
        p4 = poller.next(timeout=2.0)
        self.assertEqual(p4.as_int(), 0 * 10000 + 2 * 100 + 1)
        self.assertEqual(g.node_options_version("det"), 1)

        # Replace mode drops omitted key scale (reverts to default 1) and sets threshold=0.2
        v3 = g.update_node_options(
            "det",
            json.dumps({"threshold": 0.2}),
            mode=lmflow.OptionsUpdateMode.REPLACE,
        )
        self.assertEqual(v3, 3)
        inp.send(lmflow.Packet.from_float(0.6, 5))
        p5 = poller.next(timeout=2.0)
        self.assertEqual(p5.as_int(), 1 * 10000 + 1 * 100 + 3)
        self.assertEqual(g.node_options_version("det"), 3)
        self.assertEqual(json.loads(g.node_options_json("det")), {"threshold": 0.2})

        # Stale effective_ts <= last_claimed_ts (5) raises synchronously
        with self.assertRaises(RuntimeError):
            g.update_node_options("det", {"threshold": 0.4}, effective_ts=5)

        inp.close()
        g.wait_done()

    def test_builtin_cpp_plugin_crop_live_options(self) -> None:
        # Built-in C++ kernels are loaded via Plugin ABI v3 (register_kernel_hooks) in Python!
        yaml = """
input_ports: [img]
output_ports: [cropped]
nodes:
  - name: crop
    kernel: CropKernel
    input_ports: [img]
    output_ports: [cropped]
    options:
      x: 0
      y: 0
      width: 4
      height: 4
"""
        g = lmflow.Graph.from_yaml(yaml)
        inp = g.input("img")
        poller = g.add_poller("cropped")
        g.start()

        img = np.arange(8 * 8 * 3, dtype=np.uint8).reshape((8, 8, 3))
        inp.send(lmflow.Packet.from_numpy(img, 1))
        out1 = poller.next(timeout=2.0)
        self.assertEqual(out1.as_numpy().shape, (4, 4, 3))

        # Live ROI update without teardown!
        v1 = g.update_node_options("crop", {"x": 2, "y": 1, "width": 3, "height": 5})
        self.assertEqual(v1, 1)
        inp.send(lmflow.Packet.from_numpy(img, 2))
        out2 = poller.next(timeout=2.0)
        arr2 = out2.as_numpy()
        self.assertEqual(arr2.shape, (5, 3, 3))
        np.testing.assert_array_equal(arr2, img[1:6, 2:5, :])

        # Invalid ROI update rolls back cleanly, zero drops
        g.update_node_options("crop", {"width": -1})
        inp.send(lmflow.Packet.from_numpy(img, 3))
        out3 = poller.next(timeout=2.0)
        self.assertEqual(out3.as_numpy().shape, (5, 3, 3))

        inp.close()
        g.wait_done()

    def test_live_route_rule_switching(self) -> None:
        yaml = """
input_ports: [in]
output_ports: [high, low]
nodes:
  - name: r
    type: route
    input_ports: [in]
    output_ports: [high, low]
    mode: first
    routes:
      - to: high
        when:
          metadata: score
          op: gte
          value: 80
      - to: low
        default: true
"""
        g = lmflow.Graph.from_yaml(yaml)
        inp = g.input("in")
        high = g.add_poller("high")
        low = g.add_poller("low")
        g.start()

        p = lmflow.Packet.from_int(1, 1)
        p.set_metadata("score", 60)
        inp.send(p)
        self.assertEqual(low.next(timeout=2.0).as_int(), 1)

        # Scheduled rule switch at ts=3: lower score threshold from 80 -> 50
        g.update_node_options(
            "r",
            {
                "routes": [
                    {"to": "high", "when": {"metadata": "score", "op": "gte", "value": 50}},
                    {"to": "low", "default": True},
                ]
            },
            effective_ts=3,
        )

        # Invalid route port rejected synchronously
        with self.assertRaises(ValueError):
            g.update_node_options(
                "r",
                {"routes": [{"to": "does_not_exist", "default": True}]},
            )

        p2 = lmflow.Packet.from_int(2, 2)
        p2.set_metadata("score", 60)
        inp.send(p2)
        self.assertEqual(low.next(timeout=2.0).as_int(), 2)

        p3 = lmflow.Packet.from_int(3, 3)
        p3.set_metadata("score", 60)
        inp.send(p3)
        self.assertEqual(high.next(timeout=2.0).as_int(), 3)

        inp.close()
        g.wait_done()

    def test_kernel_runner_live_options(self) -> None:
        with lmflow.KernelRunner(
            "PyLiveThreshold",
            input_ports=1,
            output_ports=1,
            options={"threshold": 0.7, "scale": 1},
        ) as r:
            r.initialize()
            r.begin_run()
            self.assertEqual(r.options_version(), 0)

            r.add_input(0, lmflow.Packet.from_float(0.6, 1))
            r.process(1)
            out0 = r.try_next(0)
            self.assertIsNotNone(out0)
            self.assertEqual(out0.as_int(), 0 * 10000 + 1 * 100 + 0)

            v1 = r.update_options({"threshold": 0.4, "scale": 3})
            self.assertEqual(v1, 1)
            self.assertEqual(r.options_version(), 1)

            r.add_input(0, lmflow.Packet.from_float(0.6, 2))
            r.process(2)
            out1 = r.try_next(0)
            self.assertEqual(out1.as_int(), 1 * 10000 + 3 * 100 + 1)

            # Invalid update raises and rolls back cleanly
            with self.assertRaises(RuntimeError):
                r.update_options({"threshold": -0.5})
            self.assertEqual(r.options_version(), 1)
            r.add_input(0, lmflow.Packet.from_float(0.6, 3))
            r.process(3)
            out2 = r.try_next(0)
            self.assertEqual(out2.as_int(), 1 * 10000 + 3 * 100 + 1)

            # String mode ("replace" / "merge") matches Graph.update_node_options ergonomics
            v2 = r.update_options({"threshold": 0.2}, mode="replace")
            self.assertEqual(v2, 2)
            r.add_input(0, lmflow.Packet.from_float(0.6, 4))
            r.process(4)
            out3 = r.try_next(0)
            self.assertEqual(out3.as_int(), 1 * 10000 + 1 * 100 + 2)

            with self.assertRaises(ValueError):
                r.update_options({"threshold": 0.2}, mode="bogus")

            r.end_run()
            r.shutdown()


if __name__ == "__main__":
    unittest.main()
