import threading
import unittest

import lmflow


@lmflow.kernel("BlockingRunnerThreadSafety")
class BlockingRunnerThreadSafety(lmflow.Kernel):
    entered = threading.Event()
    release = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def process(self, cc):
        with type(self).calls_lock:
            type(self).calls += 1
        type(self).entered.set()
        if not type(self).release.wait(5):
            raise RuntimeError("test did not release blocking runner")
        cc.emit(0, cc.input(0).as_int())


class TestKernelRunnerThreadSafety(unittest.TestCase):
    def setUp(self):
        BlockingRunnerThreadSafety.entered.clear()
        BlockingRunnerThreadSafety.release.clear()
        BlockingRunnerThreadSafety.calls = 0

    def tearDown(self):
        BlockingRunnerThreadSafety.release.set()

    def test_native_calls_on_one_runner_cannot_overlap(self):
        errors = []
        first_done = threading.Event()
        second_started = threading.Event()
        second_done = threading.Event()
        second_result = []

        with lmflow.KernelRunner("BlockingRunnerThreadSafety") as runner:
            runner.add_input(0, 42, ts=7)

            def process():
                try:
                    runner.process(7)
                except BaseException as error:
                    errors.append(error)
                finally:
                    first_done.set()

            def try_next():
                second_started.set()
                try:
                    second_result.append(runner.try_next())
                except BaseException as error:
                    errors.append(error)
                finally:
                    second_done.set()

            first = threading.Thread(target=process, daemon=True)
            second = threading.Thread(target=try_next, daemon=True)
            first.start()
            second_started.clear()
            try:
                self.assertTrue(BlockingRunnerThreadSafety.entered.wait(5))
                second.start()
                self.assertTrue(second_started.wait(5))
                self.assertFalse(
                    second_done.wait(0.5),
                    "try_next entered native runner state while process was still running",
                )
            finally:
                BlockingRunnerThreadSafety.release.set()
                first.join(5)
                if second.ident is not None:
                    second.join(5)

            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            self.assertTrue(first_done.is_set())
            self.assertTrue(second_done.is_set())
            self.assertEqual(errors, [])
            self.assertEqual(BlockingRunnerThreadSafety.calls, 1)
            self.assertEqual(len(second_result), 1)
            self.assertEqual(second_result[0].as_int(), 42)


if __name__ == "__main__":
    unittest.main()
