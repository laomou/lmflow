"""Fault injection for every Python -> C ABI callback boundary.

The private hooks throw real C++ exceptions (including a non-std::exception value)
inside the engine's callback path. A regression that lets one escape would abort
the process instead of producing a normal unittest failure.
"""

import gc
import json
import re
import sys
import unittest
from unittest import mock

import numpy as np

import lmflow
from lmflow import _native


@lmflow.kernel("TrampolineFaultKernel")
class TrampolineFaultKernel(lmflow.Kernel):
    def process(self, cc):
        pass


@lmflow.kernel("TrampolineBrokenCreateKernel")
class TrampolineBrokenCreateKernel(lmflow.Kernel):
    def __init__(self):
        raise ValueError("injected Python create exception")

    def process(self, cc):
        pass


@lmflow.kernel("TrampolineBrokenContractKernel")
class TrampolineBrokenContractKernel(lmflow.Kernel):
    @staticmethod
    def get_contract(contract):
        raise ValueError("injected Python contract exception")

    def process(self, cc):
        pass


@lmflow.kernel("TrampolineLogKernel")
class TrampolineLogKernel(lmflow.Kernel):
    def process(self, cc):
        cc.log(2, "trampoline fault test log")


@lmflow.kernel("TrampolineForwardKernel")
class TrampolineForwardKernel(lmflow.Kernel):
    @staticmethod
    def get_contract(contract):
        contract.input_set_any(0)
        contract.output_set_any(0)

    def process(self, cc):
        cc.forward(0, 0)


FAULTS = (
    ("std", r"injected C\+\+ callback exception"),
    ("nonstandard", "non-standard exception"),
)


def forward_graph():
    return lmflow.Graph.from_yaml("""
nodes:
  - {kernel: TrampolineForwardKernel, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
""")


class TestCallbackExceptionIsolation(unittest.TestCase):
    def setUp(self):
        _native._clear_callback_fault()

    def tearDown(self):
        _native._clear_callback_fault()
        _native.set_log_callback(None)

    def assert_fault_consumed(self):
        self.assertFalse(_native._callback_fault_pending())

    def test_status_callbacks_return_kernel_errors(self):
        for kind, message in FAULTS:
            for stage in ("initialize", "begin_run", "process", "end_run", "shutdown"):
                with self.subTest(kind=kind, stage=stage):
                    _native._arm_callback_fault(stage, kind)
                    if stage == "initialize":
                        with self.assertRaisesRegex(lmflow.KernelError, message):
                            with lmflow.KernelRunner(
                                "TrampolineFaultKernel", input_ports=1, output_ports=0
                            ):
                                pass
                    else:
                        with lmflow.KernelRunner(
                            "TrampolineFaultKernel", input_ports=1, output_ports=0
                        ) as runner:
                            if stage != "begin_run":
                                runner.begin_run()
                            if stage == "process":
                                runner.add_input(0, 1, ts=0)
                                action = lambda: runner.process(0)
                            elif stage == "end_run":
                                action = runner.end_run
                            elif stage == "shutdown":
                                action = runner.shutdown
                            else:
                                action = runner.begin_run
                            with self.assertRaisesRegex(lmflow.KernelError, message):
                                action()
                            if stage == "shutdown":
                                report = json.loads(runner.cleanup_report_json())
                                self.assertTrue(
                                    any(
                                        re.search(message, failure["error"])
                                        for failure in report["failures"]
                                    ),
                                    report,
                                )
                    self.assert_fault_consumed()

    def test_create_failure_returns_null_instead_of_crossing_abi(self):
        for kind, _ in FAULTS:
            with self.subTest(kind=kind):
                _native._arm_callback_fault("create", kind)
                with self.assertRaisesRegex(lmflow.KernelError, "instance is null"):
                    with lmflow.KernelRunner(
                        "TrampolineFaultKernel", input_ports=1, output_ports=0
                    ) as runner:
                        runner.begin_run()
                self.assert_fault_consumed()

    def test_python_create_failure_returns_null_instead_of_crossing_abi(self):
        with mock.patch.object(sys, "unraisablehook") as unraisablehook:
            with self.assertRaisesRegex(lmflow.KernelError, "instance is null"):
                with lmflow.KernelRunner(
                    "TrampolineBrokenCreateKernel", input_ports=1, output_ports=0
                ) as runner:
                    runner.begin_run()
            unraisablehook.assert_called()

    def test_python_contract_failure_sets_engine_error(self):
        with self.assertRaisesRegex(RuntimeError, "injected Python contract exception"):
            lmflow.KernelRunner(
                "TrampolineBrokenContractKernel", input_ports=1, output_ports=0
            )

    def test_contract_failure_sets_engine_error(self):
        for kind, message in FAULTS:
            with self.subTest(kind=kind):
                _native._arm_callback_fault("contract", kind)
                with self.assertRaisesRegex(RuntimeError, message):
                    lmflow.KernelRunner("TrampolineFaultKernel", input_ports=1, output_ports=0)
                self.assert_fault_consumed()

    def test_destroy_failure_still_releases_instance(self):
        for kind, _ in FAULTS:
            with self.subTest(kind=kind):
                runner = lmflow.KernelRunner(
                    "TrampolineFaultKernel", input_ports=1, output_ports=0
                )
                _native._arm_callback_fault("destroy", kind)
                del runner
                gc.collect()
                self.assert_fault_consumed()

    def test_numpy_release_failure_still_cleans_up_and_restores_writability(self):
        for kind, _ in FAULTS:
            with self.subTest(kind=kind):
                source = np.arange(8, dtype=np.float32)
                packet = lmflow.Packet.from_numpy(source)
                self.assertFalse(source.flags.writeable)
                _native._arm_callback_fault("numpy.release", kind)
                del packet
                gc.collect()
                self.assertTrue(source.flags.writeable)
                self.assert_fault_consumed()

    def test_numpy_release_fault_waits_for_the_final_reference(self):
        source = np.arange(8, dtype=np.float32)
        first = lmflow.Packet.from_numpy(source)
        second = lmflow.Packet.from_numpy(source)
        _native._arm_callback_fault("numpy.release", "std")
        del first
        gc.collect()
        self.assertTrue(_native._callback_fault_pending())
        self.assertFalse(source.flags.writeable)
        del second
        gc.collect()
        self.assertTrue(source.flags.writeable)
        self.assert_fault_consumed()

    def test_observer_failure_is_dropped_and_graph_completes(self):
        for kind, _ in FAULTS:
            with self.subTest(kind=kind):
                seen = []
                with forward_graph() as graph:
                    graph.observe("out", lambda packet: seen.append(packet.as_int()))
                    graph.start()
                    _native._arm_callback_fault("observer", kind)
                    graph.input("in").send(7, ts=0)
                    graph.close_all_inputs()
                    graph.wait_done(timeout=5)
                self.assertEqual(seen, [])
                self.assert_fault_consumed()

    def test_wakeup_failure_is_dropped_and_graph_can_close(self):
        for kind, _ in FAULTS:
            with self.subTest(kind=kind):
                with forward_graph() as graph:
                    graph._g.set_wakeup_callback(lambda: None)
                    graph.start()
                    _native._arm_callback_fault("wakeup", kind)
                    # Closing an idle input synchronously requests a graph wakeup.
                    graph.close_all_inputs()
                    graph.wait_done(timeout=5)
                self.assert_fault_consumed()

    def test_python_observer_error_is_reported_as_unraisable(self):
        def fail_observer(packet):
            raise ValueError("injected Python observer exception")

        with mock.patch.object(sys, "unraisablehook") as unraisablehook:
            with forward_graph() as graph:
                graph.observe("out", fail_observer)
                graph.start()
                graph.input("in").send(7, ts=0)
                graph.close_all_inputs()
                graph.wait_done(timeout=5)
            unraisablehook.assert_called()

    def test_python_wakeup_error_is_reported_as_unraisable(self):
        def fail_wakeup():
            raise ValueError("injected Python wakeup exception")

        with mock.patch.object(sys, "unraisablehook") as unraisablehook:
            with forward_graph() as graph:
                graph._g.set_wakeup_callback(fail_wakeup)
                graph.start()
                graph.close_all_inputs()
                graph.wait_done(timeout=5)
            unraisablehook.assert_called()

    def test_log_failure_is_dropped_and_process_succeeds(self):
        for kind, _ in FAULTS:
            with self.subTest(kind=kind):
                _native.set_log_callback(lambda level, message: None)
                with lmflow.KernelRunner(
                    "TrampolineLogKernel", input_ports=1, output_ports=0
                ) as runner:
                    runner.begin_run()
                    runner.add_input(0, 1, ts=0)
                    _native._arm_callback_fault("log", kind)
                    runner.process(0)
                self.assert_fault_consumed()

    def test_python_void_callback_error_is_reported_as_unraisable(self):
        def fail_log(level, message):
            raise ValueError("injected Python log callback exception")

        _native.set_log_callback(fail_log)
        with mock.patch.object(sys, "unraisablehook") as unraisablehook:
            with lmflow.KernelRunner(
                "TrampolineLogKernel", input_ports=1, output_ports=0
            ) as runner:
                runner.begin_run()
                runner.add_input(0, 1, ts=0)
                runner.process(0)
            unraisablehook.assert_called()


if __name__ == "__main__":
    unittest.main()
