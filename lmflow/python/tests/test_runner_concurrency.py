import threading
import unittest

import lmflow


PROCESS_ENTERED = threading.Event()
PROCESS_RELEASE = threading.Event()
SECOND_CALL_ENTERED = threading.Event()
SECOND_CALL_DONE = threading.Event()


@lmflow.kernel("BlockingRunnerProbe")
class BlockingRunnerProbe(lmflow.Kernel):
    def process(self, cc):
        PROCESS_ENTERED.set()
        if not PROCESS_RELEASE.wait(5):
            raise RuntimeError("test did not release the blocking process callback")
        cc.forward(0, 0)


class TestKernelRunnerConcurrency(unittest.TestCase):
    def setUp(self):
        PROCESS_ENTERED.clear()
        PROCESS_RELEASE.clear()
        SECOND_CALL_ENTERED.clear()
        SECOND_CALL_DONE.clear()

    def tearDown(self):
        PROCESS_RELEASE.set()

    def test_blocking_process_serializes_try_next(self):
        runner = lmflow.KernelRunner(
            "BlockingRunnerProbe", input_ports=1, output_ports=1
        )
        runner.initialize()
        runner.begin_run()
        runner.add_input(0, 41, ts=7)
        results = {}
        errors = []

        def process():
            try:
                runner.process(7)
            except BaseException as exc:  # surfaced in the test thread below
                errors.append(exc)

        def try_next():
            SECOND_CALL_ENTERED.set()
            try:
                results["packet"] = runner.try_next(0)
            except BaseException as exc:
                errors.append(exc)
            finally:
                SECOND_CALL_DONE.set()

        process_thread = threading.Thread(target=process, daemon=True)
        reader_thread = threading.Thread(target=try_next, daemon=True)
        process_thread.start()
        try:
            self.assertTrue(PROCESS_ENTERED.wait(5), "process callback did not start")
            reader_thread.start()
            self.assertTrue(
                SECOND_CALL_ENTERED.wait(5), "second native call did not start"
            )
            self.assertFalse(
                SECOND_CALL_DONE.wait(0.1),
                "try_next completed while process still held the runner",
            )
        finally:
            PROCESS_RELEASE.set()
            process_thread.join(5)
            if reader_thread.ident is not None:
                reader_thread.join(5)

        self.assertFalse(process_thread.is_alive(), "process thread deadlocked")
        self.assertFalse(reader_thread.is_alive(), "reader thread deadlocked")
        self.assertEqual(errors, [])
        self.assertTrue(SECOND_CALL_DONE.is_set())
        self.assertIsNotNone(results.get("packet"))
        self.assertEqual(results["packet"].as_int(), 41)
        runner.end_run()
        runner.shutdown()


if __name__ == "__main__":
    unittest.main()
