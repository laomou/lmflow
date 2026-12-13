#!/usr/bin/env python3
"""Python log callback lifecycle regressions."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest


class LogCallbackLifecycleTests(unittest.TestCase):
    def run_python(self, script: str, timeout: float = 10.0) -> None:
        completed = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )

    def test_replacement_releases_gil_and_keeps_callback_alive_until_quiescence(self):
        self.run_python(
            r'''
            import threading
            import time

            import lmflow

            started = threading.Event()
            release = threading.Event()
            destroyed = threading.Event()
            setter_started = threading.Event()
            armed = threading.Event()

            class BlockingCallback:
                def __call__(self, level, message):
                    # Graph construction also emits logs; only block once workers are running.
                    if not armed.is_set():
                        return
                    started.set()
                    # The subprocess timeout turns a held-GIL deadlock into a test failure.
                    release.wait()

                def __del__(self):
                    destroyed.set()

            callback = BlockingCallback()
            lmflow.set_log_callback(callback)
            del callback

            graph = lmflow.Graph.from_yaml("""
            executors:
              - { name: cpu, type: ThreadPoolExecutor, num_threads: 2 }
            nodes:
              - { name: src, kernel: RangeSourceKernel, executor: cpu,
                  input_ports: [], output_ports: [out],
                  options: { count: 1000000 }, rate: 10000.0 }
              - { name: sink, kernel: SinkKernel, executor: cpu,
                  input_ports: [out], output_ports: [] }
            """)
            graph.start()
            armed.set()
            try:
                assert started.wait(5.0), "log callback was not invoked"

                def replace_callback():
                    setter_started.set()
                    lmflow.set_log_callback(None)

                setter = threading.Thread(target=replace_callback)
                setter.start()
                assert setter_started.wait(5.0)
                time.sleep(0.1)
                assert not destroyed.is_set(), "callback destroyed while still executing"
                release.set()
                setter.join(5.0)
                assert not setter.is_alive(), "set_log_callback(None) deadlocked"
                assert destroyed.wait(5.0), "old callback was not released after quiescence"
            finally:
                release.set()
                graph.close()
            '''
        )

    def test_callback_can_clear_itself(self):
        self.run_python(
            r'''
            import lmflow

            calls = []

            def callback(level, message):
                calls.append(message)
                lmflow.set_log_callback(None)

            lmflow.set_log_callback(callback)
            with lmflow.Graph.from_yaml("""
            executors:
              - { name: cpu, type: ThreadPoolExecutor, num_threads: 1 }
            nodes:
              - { name: src, kernel: RangeSourceKernel, executor: cpu,
                  input_ports: [], output_ports: [out], options: { count: 5 } }
              - { name: sink, kernel: SinkKernel, executor: cpu,
                  input_ports: [out], output_ports: [] }
            """) as graph:
                graph.start()
                graph.wait_done(timeout=5.0)
            assert calls, "log callback was not invoked"
            '''
        )

    def test_callback_installed_at_interpreter_shutdown_does_not_crash(self):
        script = """
        import lmflow

        lmflow.set_log_callback(lambda level, message: None)
        """
        for _ in range(3):
            with self.subTest(iteration=_):
                self.run_python(script)


if __name__ == "__main__":
    unittest.main()
