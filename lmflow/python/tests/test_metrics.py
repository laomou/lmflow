#!/usr/bin/env python3
"""Tests for live graph statistics and the Prometheus exporter."""

from __future__ import annotations

import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

import lmflow
from lmflow.metrics import (
    GraphStatsSnapshot,
    PrometheusExporter,
    capture_graph,
    render_prometheus,
)


def _node(
    name="worker",
    kernel="TMetricsDouble",
    *,
    running=True,
    running_for_us=1_500_000,
    processed=7,
    errors=2,
    total_process_us=2_500_000,
    max_process_us=750_000,
    packets_in=11,
    packets_out=10,
    peak_queue_depth=4,
    queued=3,
):
    return lmflow.NodeStats(
        node_name=name,
        kernel_name=kernel,
        running=running,
        running_for_us=running_for_us,
        processed=processed,
        errors=errors,
        total_process_us=total_process_us,
        max_process_us=max_process_us,
        packets_in=packets_in,
        packets_out=packets_out,
        peak_queue_depth=peak_queue_depth,
        queued=queued,
    )


def _queue(
    node="worker",
    port="in",
    producer="source",
    *,
    packet_capacity=8,
    queued_packets=3,
    queued_bytes=96,
    reserved_packets=1,
    peak_queued_packets=5,
    peak_queued_bytes=160,
    blocked=True,
    blocked_for_us=250_000,
    block_events=6,
    total_blocked_us=1_750_000,
):
    return lmflow.InputQueueStats(
        node_name=node,
        port_name=port,
        producer_name=producer,
        packet_capacity=packet_capacity,
        queued_packets=queued_packets,
        queued_bytes=queued_bytes,
        reserved_packets=reserved_packets,
        peak_queued_packets=peak_queued_packets,
        peak_queued_bytes=peak_queued_bytes,
        blocked=blocked,
        blocked_for_us=blocked_for_us,
        block_events=block_events,
        total_blocked_us=total_blocked_us,
    )


class FakeGraph:
    def __init__(self, nodes, queues, port_counts=None, state=lmflow.GraphState.RUNNING):
        self.state = state
        self._nodes = list(nodes)
        self._queues = {
            (node, port): queue
            for node, port_queues in enumerate(queues)
            for port, queue in enumerate(port_queues)
        }
        self._port_counts = port_counts or {}
        self.node_stats_calls = []
        self.queue_stats_calls = []
        self.port_count_calls = []

    def node_count(self):
        return len(self._nodes)

    def node_input_port_count(self, node):
        self.port_count_calls.append(node)
        return self._port_counts.get(node, 0)

    def node_stats(self, node):
        self.node_stats_calls.append(node)
        return self._nodes[node]

    def input_queue_stats(self, node, port):
        self.queue_stats_calls.append((node, port))
        return self._queues[(node, port)]


class CaptureGraphTests(unittest.TestCase):
    def test_capture_reads_each_node_and_input_port(self):
        first = _node("first")
        second = _node("second", running=False)
        first_queue = _queue(node="first")
        second_queue = _queue(node="second", port="left")
        graph = FakeGraph(
            [first, second],
            [[first_queue], [second_queue]],
            port_counts={0: 1, 1: 1},
        )

        snapshot = capture_graph(graph, "pipeline")

        self.assertEqual(snapshot.graph_label, "pipeline")
        self.assertEqual(snapshot.state, lmflow.GraphState.RUNNING)
        self.assertEqual(snapshot.nodes, (first, second))
        self.assertEqual(snapshot.input_queues, (first_queue, second_queue))
        self.assertEqual(graph.node_stats_calls, [0, 1])
        self.assertEqual(graph.port_count_calls, [0, 1])
        self.assertEqual(graph.queue_stats_calls, [(0, 0), (1, 0)])

    def test_capture_defaults_graph_label_and_rejects_non_string(self):
        snapshot = capture_graph(FakeGraph([], []))
        self.assertEqual(snapshot.graph_label, "default")
        with self.assertRaisesRegex(TypeError, "graph_label must be a string"):
            capture_graph(FakeGraph([], []), 3)


class RenderPrometheusTests(unittest.TestCase):
    def test_metric_names_types_labels_and_units(self):
        special = 'node"\\\nname'
        snapshot = GraphStatsSnapshot(
            graph_label='graph"\\\nname',
            state=lmflow.GraphState.RUNNING,
            nodes=(_node(special),),
            input_queues=(_queue(node=special, port='in"\\\n', producer="upstream"),),
        )

        text = render_prometheus(snapshot)

        self.assertTrue(text.endswith("\n"))
        self.assertIn(
            'lmflow_graph_run_status{graph="graph\\"\\\\\\nname",state="running"} 1',
            text,
        )
        self.assertIn(
            'lmflow_node_processed_total{graph="graph\\"\\\\\\nname",'
            'node="node\\"\\\\\\nname",kernel="TMetricsDouble"} 7',
            text,
        )
        self.assertIn(
            'lmflow_input_queue_depth{graph="graph\\"\\\\\\nname",'
            'node="node\\"\\\\\\nname",port="in\\"\\\\\\n",producer="upstream"} 3',
            text,
        )
        self.assertIn(
            'lmflow_node_process_seconds_total{graph="graph\\"\\\\\\nname",'
            'node="node\\"\\\\\\nname",kernel="TMetricsDouble"} 2.5',
            text,
        )
        self.assertIn(
            'lmflow_node_process_seconds_max{graph="graph\\"\\\\\\nname",'
            'node="node\\"\\\\\\nname",kernel="TMetricsDouble"} 0.75',
            text,
        )
        self.assertIn(
            'lmflow_node_running_seconds{graph="graph\\"\\\\\\nname",'
            'node="node\\"\\\\\\nname",kernel="TMetricsDouble"} 1.5',
            text,
        )
        self.assertIn(
            'lmflow_input_queue_blocked_seconds{graph="graph\\"\\\\\\nname",'
            'node="node\\"\\\\\\nname",port="in\\"\\\\\\n",producer="upstream"} 0.25',
            text,
        )
        self.assertIn(
            'lmflow_input_queue_blocked_seconds_total{graph="graph\\"\\\\\\nname",'
            'node="node\\"\\\\\\nname",port="in\\"\\\\\\n",producer="upstream"} 1.75',
            text,
        )
        self.assertIn("# TYPE lmflow_node_processed_total counter", text)
        self.assertIn("# TYPE lmflow_node_queue_depth gauge", text)
        self.assertIn("# TYPE lmflow_input_queue_block_events_total counter", text)
        self.assertEqual(text.count("# HELP lmflow_node_processed_total "), 1)

    def test_graph_aggregates_and_empty_graph(self):
        snapshot = GraphStatsSnapshot(
            graph_label="g",
            state=lmflow.GraphState.TERMINATED,
            nodes=(
                _node("a", processed=2, errors=1, packets_in=3, packets_out=2,
                      queued=1, peak_queue_depth=2, total_process_us=1_000_000),
                _node("b", running=False, processed=4, errors=0, packets_in=4,
                      packets_out=4, queued=2, peak_queue_depth=5,
                      total_process_us=3_000_000),
            ),
            input_queues=(),
        )

        text = render_prometheus(snapshot)

        self.assertIn('lmflow_graph_run_status{graph="g",state="terminated"} 1', text)
        self.assertIn('lmflow_graph_processed_total{graph="g"} 6', text)
        self.assertIn('lmflow_graph_errors_total{graph="g"} 1', text)
        self.assertIn('lmflow_graph_packets_in_total{graph="g"} 7', text)
        self.assertIn('lmflow_graph_packets_out_total{graph="g"} 6', text)
        self.assertIn('lmflow_graph_queue_depth{graph="g"} 3', text)
        self.assertIn('lmflow_graph_peak_queue_depth{graph="g"} 5', text)
        self.assertIn('lmflow_graph_process_seconds_total{graph="g"} 4.0', text)
        self.assertIn('lmflow_graph_running_nodes{graph="g"} 1', text)

        empty = render_prometheus(
            GraphStatsSnapshot("empty", lmflow.GraphState.CREATED, (), ())
        )
        self.assertIn('lmflow_graph_nodes{graph="empty"} 0', empty)
        self.assertIn('lmflow_graph_peak_queue_depth{graph="empty"} 0', empty)
        self.assertNotIn("lmflow_node_processed_total", empty)

    def test_graph_run_status_is_one_hot_across_transitions(self):
        states = (
            (lmflow.GraphState.CREATED, "created"),
            (lmflow.GraphState.INITIALIZED, "initialized"),
            (lmflow.GraphState.RUNNING, "running"),
            (lmflow.GraphState.DRAINING, "draining"),
            (lmflow.GraphState.TERMINATED, "terminated"),
            (999, "unknown"),
        )
        state_names = [name for _, name in states]

        for state, active_name in states:
            with self.subTest(state=active_name):
                text = render_prometheus(
                    GraphStatsSnapshot("transition", state, (), ())
                )
                status_lines = [
                    line
                    for line in text.splitlines()
                    if line.startswith("lmflow_graph_run_status{")
                ]
                self.assertEqual(len(status_lines), len(state_names))
                for name in state_names:
                    self.assertIn(
                        f'lmflow_graph_run_status{{graph="transition",state="{name}"}} '
                        f'{1 if name == active_name else 0}',
                        text,
                    )


class MetricsHTTPTests(unittest.TestCase):
    def setUp(self):
        self.graph = FakeGraph([_node()], [[_queue()]], port_counts={0: 1})
        self.exporter = PrometheusExporter(self.graph, "http")

    def test_get_and_head_metrics(self):
        with self.exporter.serve(port=0) as server:
            host, port = server.address
            url = "http://{}:{}/metrics".format(host, port)

            with urllib.request.urlopen(url, timeout=5.0) as response:
                body = response.read().decode("utf-8")
                self.assertEqual(response.status, 200)
                self.assertEqual(
                    response.headers["Content-Type"],
                    "text/plain; version=0.0.4; charset=utf-8",
                )
                self.assertEqual(response.headers["Connection"], "close")
                self.assertIn('lmflow_node_processed_total{graph="http"', body)

            request = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(request, timeout=5.0) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.read(), b"")
                self.assertGreater(int(response.headers["Content-Length"]), 0)

    def test_unknown_path_returns_404(self):
        with self.exporter.serve(port=0) as server:
            host, port = server.address
            url = "http://{}:{}/not-metrics".format(host, port)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(url, timeout=5.0)
            self.assertEqual(caught.exception.code, 404)

    def test_capture_failure_returns_503_and_server_recovers(self):
        graph = mock.Mock()
        graph.state = lmflow.GraphState.RUNNING
        graph.node_count.side_effect = RuntimeError("stats unavailable")
        exporter = PrometheusExporter(graph)

        with exporter.serve(port=0) as server:
            host, port = server.address
            url = "http://{}:{}/metrics".format(host, port)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(url, timeout=5.0)
            self.assertEqual(caught.exception.code, 503)
            self.assertEqual(caught.exception.read(), b"metrics capture failed\n")

            graph.node_count.side_effect = None
            graph.node_count.return_value = 0
            with urllib.request.urlopen(url, timeout=5.0) as response:
                self.assertEqual(response.status, 200)
                self.assertIn(b"lmflow_graph_nodes", response.read())

    def test_stop_is_idempotent_and_joins_thread(self):
        server = self.exporter.start_http_server(port=0)
        thread = server._thread
        self.assertTrue(thread.is_alive())

        server.stop()
        server.stop()

        self.assertFalse(thread.is_alive())
        self.assertFalse(server._thread.is_alive())

    def test_stop_waits_for_in_flight_scrape(self):
        started = threading.Event()
        release = threading.Event()
        original_render = self.exporter.render

        def blocked_render():
            started.set()
            if not release.wait(5.0):
                raise RuntimeError("timed out waiting to release scrape")
            return original_render()

        self.exporter.render = blocked_render
        server = self.exporter.start_http_server(port=0, shutdown_timeout=2.0)
        host, port = server.address
        url = "http://{}:{}/metrics".format(host, port)
        request_errors = []
        stop_errors = []
        stop_done = threading.Event()

        def scrape():
            try:
                with urllib.request.urlopen(url, timeout=5.0) as response:
                    self.assertEqual(response.status, 200)
                    response.read()
            except BaseException as error:
                request_errors.append(error)

        def stop():
            try:
                server.stop()
            except BaseException as error:
                stop_errors.append(error)
            finally:
                stop_done.set()

        request_thread = threading.Thread(target=scrape)
        stop_thread = threading.Thread(target=stop)
        request_thread.start()
        try:
            self.assertTrue(started.wait(5.0))
            stop_thread.start()
            server._thread.join(timeout=5.0)
            self.assertFalse(server._thread.is_alive())
            self.assertFalse(stop_done.wait(0.05))
        finally:
            release.set()
            request_thread.join(timeout=5.0)
            if stop_thread.ident is not None:
                stop_thread.join(timeout=5.0)
            server.stop()

        self.assertFalse(request_thread.is_alive())
        self.assertFalse(stop_thread.is_alive())
        self.assertEqual(request_errors, [])
        self.assertEqual(stop_errors, [])
        self.assertTrue(stop_done.is_set())

    def test_stop_timeout_can_be_retried_after_handler_finishes(self):
        started = threading.Event()
        release = threading.Event()
        original_render = self.exporter.render

        def blocked_render():
            started.set()
            if not release.wait(5.0):
                raise RuntimeError("timed out waiting to release scrape")
            return original_render()

        self.exporter.render = blocked_render
        server = self.exporter.start_http_server(port=0, shutdown_timeout=0.05)
        host, port = server.address
        url = "http://{}:{}/metrics".format(host, port)
        request_errors = []

        def scrape():
            try:
                with urllib.request.urlopen(url, timeout=5.0) as response:
                    self.assertEqual(response.status, 200)
                    response.read()
            except BaseException as error:
                request_errors.append(error)

        request_thread = threading.Thread(target=scrape)
        request_thread.start()
        try:
            self.assertTrue(started.wait(5.0))
            with self.assertRaisesRegex(TimeoutError, "in-flight requests"):
                server.stop()
            self.assertFalse(server._thread.is_alive())
            self.assertEqual(server._httpd.socket.fileno(), -1)
        finally:
            release.set()
            request_thread.join(timeout=5.0)

        self.assertFalse(request_thread.is_alive())
        self.assertEqual(request_errors, [])
        server.stop()
        server.stop()

    def test_invalid_shutdown_timeout_is_rejected(self):
        for timeout in (-1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(ValueError, "finite non-negative"):
                    self.exporter.start_http_server(
                        port=0, shutdown_timeout=timeout
                    )


@lmflow.kernel("TMetricsDouble")
class TMetricsDouble(lmflow.Kernel):
    @staticmethod
    def get_contract(c):
        c.input_set_any(0)
        c.output_set_any(0)

    def process(self, cc):
        cc.emit(0, cc.input(0).as_int() * 2)


class NativeGraphStatsTests(unittest.TestCase):
    def test_real_graph_stats_and_exporter(self):
        with lmflow.Graph.from_yaml(
            """
nodes:
  - { name: double, kernel: TMetricsDouble, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"""
        ) as graph:
            self.assertEqual(graph.node_count(), 1)
            self.assertEqual(graph.node_input_port_count(0), 1)
            out = graph.add_poller("out")
            graph.start()
            for value in range(3):
                graph.input("in").send(value, ts=value)
            graph.close_all_inputs()
            graph.wait_done(timeout=5.0)
            self.assertEqual([packet.as_int() for packet in out], [0, 2, 4])

            stats = graph.node_stats(0)
            self.assertEqual(stats.node_name, "double")
            self.assertEqual(stats.kernel_name, "TMetricsDouble")
            self.assertEqual(stats.processed, 3)
            self.assertEqual(stats.errors, 0)
            self.assertEqual(stats.packets_in, 3)
            self.assertEqual(stats.packets_out, 3)
            self.assertGreaterEqual(stats.peak_queue_depth, 1)
            self.assertEqual(stats.queued, 0)

            queue = graph.input_queue_stats(0, 0)
            self.assertEqual(queue.node_name, "double")
            self.assertEqual(queue.port_name, "in")
            self.assertEqual(queue.queued_packets, 0)
            self.assertGreaterEqual(queue.peak_queued_packets, 1)

            snapshot = capture_graph(graph, "native")
            self.assertEqual(len(snapshot.nodes), 1)
            self.assertEqual(len(snapshot.input_queues), 1)
            text = render_prometheus(snapshot)
            self.assertIn(
                'lmflow_node_processed_total{graph="native",node="double",'
                'kernel="TMetricsDouble"} 3',
                text,
            )

    def test_invalid_indices_raise_clear_errors(self):
        with lmflow.Graph.from_yaml(
            """
nodes:
  - { name: double, kernel: TMetricsDouble, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"""
        ) as graph:
            with self.assertRaises(IndexError):
                graph.node_stats(-1)
            with self.assertRaises(IndexError):
                graph.node_stats(1)
            with self.assertRaises(IndexError):
                graph.node_input_port_count(1)
            with self.assertRaises(IndexError):
                graph.input_queue_stats(0, -1)
            with self.assertRaises(IndexError):
                graph.input_queue_stats(0, 1)
            with self.assertRaises(TypeError):
                graph.node_stats(1.5)
            with self.assertRaises(TypeError):
                graph.input_queue_stats(0, "in")

    def test_uninitialized_graph_has_no_nodes(self):
        with lmflow.Graph() as graph:
            self.assertEqual(graph.node_count(), 0)


if __name__ == "__main__":
    unittest.main()
