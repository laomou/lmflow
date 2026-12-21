import unittest

import numpy as np
import lmflow


class TestNumpyView(unittest.TestCase):
    def test_numpy_view_retains_payload_across_copy_on_write(self):
        import gc
        import weakref

        source = np.arange(8, dtype=np.float32)
        source_ref = weakref.ref(source)
        packet = lmflow.Packet.from_numpy(source)
        view = packet.as_numpy()
        del source
        writable = packet.make_mutable()
        gc.collect()
        self.assertIsNotNone(source_ref())
        writable[:] = -1
        np.testing.assert_array_equal(view, np.arange(8, dtype=np.float32))
        del view
        gc.collect()
        self.assertIsNone(source_ref())

    def test_writable_view_retains_payload_across_copy_on_write(self):
        packet = lmflow.Packet.from_numpy(np.arange(8, dtype=np.float32))
        first = packet.make_mutable()
        second = packet.make_mutable()
        self.assertFalse(np.shares_memory(first, second))
        second[:] = -1
        del packet, second
        np.testing.assert_array_equal(first, np.arange(8, dtype=np.float32))

    def test_observer_view_retains_borrowed_payload_after_callback(self):
        import gc
        import weakref

        source = np.arange(8, dtype=np.float32)
        source_ref = weakref.ref(source)
        saved = []
        with lmflow.Graph.from_yaml("""
nodes:
  - {kernel: PassThroughKernel, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
""") as graph:
            graph.observe("out", lambda packet: saved.append(packet.as_numpy()))
            graph.start()
            graph.input("in").send(source, ts=0)
            graph.close_all_inputs()
            graph.wait_done(timeout=5.0)
        del source
        gc.collect()
        self.assertIsNotNone(source_ref())
        np.testing.assert_array_equal(saved[0], np.arange(8, dtype=np.float32))
        saved.clear()
        gc.collect()
        self.assertIsNone(source_ref())

    def test_writable_views_become_readonly_after_transfer_or_as_numpy(self):
        with lmflow.Graph.from_yaml("""
nodes:
  - {kernel: PassThroughKernel, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
""") as graph:
            pkt, arr = graph.new_buffer((4,), np.float32)
            arr[:] = [1.0, 2.0, 3.0, 4.0]
            self.assertTrue(arr.flags.writeable)
            poller = graph.add_poller("out")
            graph.start()
            graph.input("in").send(pkt, ts=0)
            self.assertFalse(arr.flags.writeable)
            with self.assertRaises(ValueError):
                arr[0] = 99.0
            out_pkt = poller.next(timeout=5.0)
            np.testing.assert_array_equal(out_pkt.as_numpy(), [1.0, 2.0, 3.0, 4.0])
            np.testing.assert_array_equal(arr, [1.0, 2.0, 3.0, 4.0])
            graph.close_all_inputs()
            graph.wait_done(timeout=5.0)

        # as_numpy() on a packet with an outstanding writable view must revoke writability.
        pkt = lmflow.Packet.from_numpy(np.arange(4, dtype=np.float32))
        writable = pkt.make_mutable()
        self.assertTrue(writable.flags.writeable)
        writable[0] = 10.0
        readonly = pkt.as_numpy()
        self.assertFalse(writable.flags.writeable)
        with self.assertRaises(ValueError):
            writable[0] = 20.0
        np.testing.assert_array_equal(readonly, [10.0, 1.0, 2.0, 3.0])

        # Context.new_buffer + emit must revoke writability before handing the packet to the runtime.
        emitted_views = []

        @lmflow.kernel("TRevokeContextBuffer")
        class EmitBuffer(lmflow.Kernel):
            def process(self, ctx):
                buf_pkt, buf_arr = ctx.new_buffer((3,), np.float32)
                buf_arr[:] = [7.0, 8.0, 9.0]
                ctx.emit(0, buf_pkt)
                emitted_views.append(buf_arr)

        with lmflow.KernelRunner("TRevokeContextBuffer") as runner:
            runner.add_input(0, 1)
            runner.process(0)
            out = runner.try_next()
            self.assertEqual(len(emitted_views), 1)
            self.assertFalse(emitted_views[0].flags.writeable)
            with self.assertRaises(ValueError):
                emitted_views[0][0] = -1.0
            np.testing.assert_array_equal(out.as_numpy(), [7.0, 8.0, 9.0])

    def test_dropping_writable_view_preserves_zero_copy_make_mutable(self):
        pkt = lmflow.Packet.from_numpy(np.arange(8, dtype=np.float32))
        first = pkt.make_mutable()
        first_addr = first.ctypes.data
        del first
        second = pkt.make_mutable()
        self.assertEqual(second.ctypes.data, first_addr)

        with lmflow.Graph.from_yaml("""
nodes:
  - {kernel: PassThroughKernel, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
""") as graph:
            buf_pkt, buf_arr = graph.new_buffer((8,), np.float32)
            buf_arr[:] = 3.0
            buf_addr = buf_arr.ctypes.data
            del buf_arr
            poller = graph.add_poller("out")
            graph.start()
            graph.input("in").send(buf_pkt, ts=0)
            out_pkt = poller.next(timeout=5.0)
            out_writable = out_pkt.make_mutable()
            self.assertEqual(out_writable.ctypes.data, buf_addr)
            graph.close_all_inputs()
            graph.wait_done(timeout=5.0)
