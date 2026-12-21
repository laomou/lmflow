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

        import numpy as np

        owned_packet = lmflow.Packet.from_int(77, ts=1)
        with self.assertRaisesRegex(ValueError, "only valid during its kernel callback"):
            saved[0].emit(0, owned_packet)
        # Lifetime check must run before packet conversion/surrender.
        self.assertEqual(owned_packet.as_int(), 77)

        arr = np.arange(4, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "only valid during its kernel callback"):
            saved[0].emit(0, arr)
        self.assertTrue(arr.flags.writeable)

        with self.assertRaisesRegex(ValueError, "only valid during its kernel callback"):
            saved[0].new_buffer((4,), np.float32)

    def test_contract_rejects_access_after_get_contract(self):
        saved = []

        @lmflow.kernel("TLifecycleContractExpiry")
        class SaveContract(lmflow.Kernel):
            @staticmethod
            def get_contract(contract):
                saved.append(contract)
                contract.input_set_any(0)
                contract.output_set_any(0)

            def process(self, ctx):
                ctx.forward(0, 0)

        with lmflow.KernelRunner("TLifecycleContractExpiry") as runner:
            runner.add_input(0, 5)
            runner.process(0)
            self.assertEqual(runner.try_next().as_int(), 5)

        self.assertEqual(len(saved), 1)
        calls = [
            lambda: saved[0].num_inputs,
            lambda: saved[0].num_outputs,
            lambda: saved[0].input_id("", 0),
            lambda: saved[0].output_id("", 0),
            lambda: saved[0].input_name(0),
            lambda: saved[0].output_name(0),
            lambda: saved[0].input_set_any(0),
            lambda: saved[0].output_set_any(0),
            lambda: saved[0].input_set_type(0, lmflow.type_id("i64")),
            lambda: saved[0].output_set_type(0, lmflow.type_id("i64")),
            lambda: saved[0].require_side_packet("x"),
        ]
        for call in calls:
            with self.subTest(call=call):
                with self.assertRaisesRegex(ValueError, "only valid during get_contract"):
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
