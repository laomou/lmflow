import gc
import unittest
import weakref

import lmflow


class PythonLifecycleTests(unittest.TestCase):
    def test_failed_registration_does_not_retain_class(self):
        def failed_empty_name():
            class EphemeralEmpty:
                pass

            reference = weakref.ref(EphemeralEmpty)
            try:
                lmflow.register_kernel("", EphemeralEmpty)
            except Exception:
                pass
            return reference

        def failed_duplicate():
            @lmflow.kernel("TLifecycleDuplicate")
            class Original(lmflow.Kernel):
                def process(self, ctx):
                    ctx.forward(0, 0)

            class EphemeralDuplicate:
                pass

            reference = weakref.ref(EphemeralDuplicate)
            try:
                lmflow.register_kernel("TLifecycleDuplicate", EphemeralDuplicate)
            except Exception:
                pass
            return Original, reference

        empty_reference = failed_empty_name()
        original, duplicate_reference = failed_duplicate()
        gc.collect()
        self.assertIsNone(empty_reference())
        self.assertIsNone(duplicate_reference())
        self.assertIsNotNone(weakref.ref(original)())

    def test_context_rejects_access_after_callback(self):
        saved = []

        @lmflow.kernel("TLifecycleContextExpiry")
        class SaveContext(lmflow.Kernel):
            def process(self, ctx):
                saved.append(ctx)
                ctx.emit(0, ctx.input(0).as_int())

        with lmflow.KernelRunner("TLifecycleContextExpiry") as runner:
            runner.add_input(0, 17)
            runner.process(0)
            self.assertEqual(runner.try_next().as_int(), 17)

        calls = [
            lambda: saved[0].num_inputs,
            lambda: saved[0].input(0),
            lambda: saved[0].input_at(0, 0),
            lambda: saved[0].option_int("missing", 0),
            lambda: saved[0].emit(0, 1),
            lambda: saved[0].source_done(),
            lambda: saved[0].set_error("late"),
            lambda: saved[0].termination_kind,
        ]
        for call in calls:
            with self.subTest(call=call):
                with self.assertRaisesRegex(ValueError, "only valid during its kernel callback"):
                    call()

    def test_callback_packets_remain_readable_after_callback(self):
        retained = []

        @lmflow.kernel("TLifecycleRetainedPackets")
        class RetainPackets(lmflow.Kernel):
            @staticmethod
            def get_contract(contract):
                contract.require_side_packet("constant")

            def begin_run(self, ctx):
                retained.append(ctx.side_packet("constant"))

            def process(self, ctx):
                retained.append(ctx.input(0))
                retained.append(ctx.input_at(0, 0))
                ctx.forward(0, 0)

        with lmflow.KernelRunner(
            "TLifecycleRetainedPackets", side_packets={"constant": 99}
        ) as runner:
            runner.add_input(0, 41)
            runner.process(0)
            self.assertEqual(runner.try_next().as_int(), 41)

        self.assertEqual([packet.as_int() for packet in retained], [99, 41, 41])

    def test_observer_packet_remains_readable_after_graph_close(self):
        retained = []

        @lmflow.kernel("TLifecycleObserverSource")
        class ObserverSource(lmflow.Kernel):
            def process(self, ctx):
                ctx.emit(0, 123, ts=7)
                ctx.source_done()

        graph = lmflow.Graph.from_yaml(
            """
nodes:
  - { name: source, kernel: TLifecycleObserverSource, input_ports: [], output_ports: [out] }
input_ports: []
output_ports: [out]
"""
        )
        graph.observe("out", retained.append)
        try:
            graph.start()
            graph.wait_done(timeout=5.0)
        finally:
            graph.close()
        self.assertEqual(len(retained), 1)
        self.assertEqual(retained[0].as_int(), 123)
        self.assertEqual(retained[0].timestamp, 7)


if __name__ == "__main__":
    unittest.main()
