import asyncio
import unittest

import lmflow


@lmflow.kernel("DoneEventLaterFailure")
class LaterFailure(lmflow.Kernel):
    def process(self, cc):
        raise RuntimeError("later branch failed")


def two_branches(right_kernel="PassThroughKernel"):
    return lmflow.Graph.from_yaml("""
nodes:
  - {kernel: PassThroughKernel, input_ports: [left], output_ports: [left_out]}
  - {kernel: %s, input_ports: [right], output_ports: [right_out]}
input_ports: [left, right]
output_ports: [left_out, right_out]
""" % right_kernel)


async def collect(events):
    return [event async for event in events]


class TestOutputDoneEvent(unittest.TestCase):
    def test_closed_output_finishes_before_other_input_is_closed(self):
        async def scenario():
            with two_branches() as graph:
                left = graph.events("left_out")
                right = graph.events("right_out")
                graph.start()
                graph.input("left").send(42, ts=7)
                graph.close_input("left")
                received = await asyncio.wait_for(collect(left), timeout=2)
                self.assertEqual(len(received), 3)
                self.assertEqual(received[0].packet.as_int(), 42)
                self.assertEqual(received[1], lmflow.TimestampBoundEvent(8))
                self.assertEqual(received[2], lmflow.DoneEvent())
                self.assertNotEqual(graph.state, lmflow.GraphState.TERMINATED)
                graph.close_input("right")
                self.assertEqual(await asyncio.wait_for(collect(right), 2), [lmflow.DoneEvent()])
                await graph.run_async(timeout=2, cancel_grace=1)
        asyncio.run(scenario())

    def test_already_waiting_empty_output_wakes_when_input_closes(self):
        async def scenario():
            with two_branches() as graph:
                left = graph.events("left_out")
                pending = asyncio.create_task(collect(left))
                await asyncio.sleep(0.01)
                self.assertFalse(pending.done())
                graph.close_input("left")
                self.assertEqual(await asyncio.wait_for(pending, 2), [lmflow.DoneEvent()])
                self.assertNotEqual(graph.state, lmflow.GraphState.TERMINATED)
                graph.close_input("right")
                await graph.run_async(timeout=2, cancel_grace=1)
        asyncio.run(scenario())

    def test_run_async_still_reports_failure_after_another_output_finishes(self):
        async def scenario():
            with two_branches("DoneEventLaterFailure") as graph:
                left = graph.events("left_out")
                graph.start()
                graph.close_input("left")
                self.assertEqual(await asyncio.wait_for(collect(left), 2), [lmflow.DoneEvent()])
                graph.input("right").send(1, ts=0)
                graph.close_input("right")
                with self.assertRaisesRegex(lmflow.KernelError, "later branch failed"):
                    await graph.run_async(timeout=2, cancel_grace=1)
        asyncio.run(scenario())

    def test_known_error_is_not_hidden_by_a_queued_done_event(self):
        async def scenario():
            with two_branches("DoneEventLaterFailure") as graph:
                left = graph.events("left_out")
                graph.start()
                graph.close_input("left")
                graph.input("right").send(1, ts=0)
                graph.close_input("right")
                with self.assertRaises(lmflow.KernelError):
                    graph.wait_done(timeout=2)
                with self.assertRaisesRegex(lmflow.KernelError, "later branch failed"):
                    await asyncio.wait_for(collect(left), 2)
        asyncio.run(scenario())

    def test_async_events_drains_tail_packets_and_done_emitted_before_terminated(self):
        class DelayedFinishPoller:
            def __init__(self, inner, trigger):
                self._inner = inner
                self._trigger = trigger
                self._triggered = False

            def try_next(self):
                if not self._triggered:
                    self._triggered = True
                    # Simulate a race where the first try_next() saw empty, and before
                    # checking graph.state == TERMINATED the graph emitted its final
                    # packet + DoneEvent and transitioned to TERMINATED.
                    self._trigger()
                    return None
                return self._inner.try_next()

            def close(self):
                return self._inner.close()

        async def scenario():
            with lmflow.Graph.from_yaml("""
nodes:
  - {kernel: PassThroughKernel, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
""") as graph:
                events = graph.events("out")
                graph.start()

                def finish_graph():
                    graph.input("in").send(42, ts=7)
                    graph.close_all_inputs()
                    graph.wait_done(timeout=2)
                    self.assertEqual(graph.state, lmflow.GraphState.TERMINATED)

                events._poller = DelayedFinishPoller(events._poller, finish_graph)
                received = await asyncio.wait_for(collect(events), timeout=2)
                self.assertEqual(len(received), 3)
                self.assertIsInstance(received[0], lmflow.PacketEvent)
                self.assertEqual(received[0].packet.as_int(), 42)
                self.assertEqual(received[1], lmflow.TimestampBoundEvent(8))
                self.assertEqual(received[2], lmflow.DoneEvent())

        asyncio.run(scenario())
