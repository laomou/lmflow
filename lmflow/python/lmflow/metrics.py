"""Prometheus metrics for live LMFlow graphs.

The exporter is pull-based: every scrape reads the graph's existing atomic
statistics. It adds no timers or instrumentation to the Rust scheduler and
requires no dependencies beyond the Python standard library.

The HTTP server binds to loopback by default. Binding it to a non-loopback
address exposes an unauthenticated, unencrypted metrics endpoint; use only
on a trusted network or behind an authenticated TLS reverse proxy.
"""

from __future__ import annotations

import math
import operator
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Tuple
from urllib.parse import urlsplit

from . import Graph, GraphState, InputQueueStats, NodeStats

__all__ = [
    "GraphStatsSnapshot",
    "PrometheusExporter",
    "MetricsServer",
    "capture_graph",
    "render_prometheus",
]

_PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


@dataclass(frozen=True)
class GraphStatsSnapshot:
    """A best-effort, read-only snapshot of one graph.

    Individual counters come from atomic reads and are not a transactionally
    consistent point-in-time view while the graph is running.
    """

    graph_label: str
    state: int
    nodes: Tuple[NodeStats, ...]
    input_queues: Tuple[InputQueueStats, ...]


def capture_graph(graph: Graph, graph_label: str = "default") -> GraphStatsSnapshot:
    """Capture current node and input-queue statistics from 'graph'.

    'graph_label' is attached to every exported series so multiple graphs can
    be scraped into the same Prometheus server.
    """
    if not isinstance(graph_label, str):
        raise TypeError("graph_label must be a string")

    state = graph.state
    nodes = tuple(graph.node_stats(index) for index in range(graph.node_count()))
    input_queues = tuple(
        graph.input_queue_stats(node_index, port_index)
        for node_index in range(len(nodes))
        for port_index in range(graph.node_input_port_count(node_index))
    )
    return GraphStatsSnapshot(graph_label, state, nodes, input_queues)


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_value(value: int | float | bool) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _seconds(microseconds: int) -> float:
    return microseconds / 1_000_000.0


class _PrometheusWriter:
    def __init__(self) -> None:
        self._lines = []
        self._families = set()

    def add(
        self,
        name: str,
        documentation: str,
        metric_type: str,
        labels: Dict[str, str],
        value: int | float | bool,
    ) -> None:
        if name not in self._families:
            self._families.add(name)
            self._lines.append(f"# HELP {name} {documentation}")
            self._lines.append(f"# TYPE {name} {metric_type}")
        label_text = ""
        if labels:
            rendered_labels = ",".join(
                f'{key}="{_escape_label(value)}"' for key, value in labels.items()
            )
            label_text = "{" + rendered_labels + "}"
        self._lines.append(f"{name}{label_text} {_format_value(value)}")

    def render(self) -> str:
        return "\n".join(self._lines) + "\n"


def render_prometheus(snapshot: GraphStatsSnapshot) -> str:
    """Render 'snapshot' in Prometheus text exposition format 0.0.4."""
    writer = _PrometheusWriter()
    graph_labels = {"graph": snapshot.graph_label}

    state_names = {
        GraphState.CREATED: "created",
        GraphState.INITIALIZED: "initialized",
        GraphState.RUNNING: "running",
        GraphState.DRAINING: "draining",
        GraphState.TERMINATED: "terminated",
    }
    current_state = state_names.get(snapshot.state, "unknown")
    for state_name in list(state_names.values()) + ["unknown"]:
        writer.add(
            "lmflow_graph_run_status",
            "Current graph state as a one-hot vector; exactly one state is 1.",
            "gauge",
            {"graph": snapshot.graph_label, "state": state_name},
            1 if state_name == current_state else 0,
        )
    writer.add(
        "lmflow_graph_nodes",
        "Number of nodes in the graph.",
        "gauge",
        graph_labels,
        len(snapshot.nodes),
    )
    writer.add(
        "lmflow_graph_running_nodes",
        "Number of nodes currently executing.",
        "gauge",
        graph_labels,
        sum(1 for node in snapshot.nodes if node.running),
    )
    writer.add(
        "lmflow_graph_processed_total",
        "Total process invocations across all nodes.",
        "counter",
        graph_labels,
        sum(node.processed for node in snapshot.nodes),
    )
    writer.add(
        "lmflow_graph_errors_total",
        "Total process errors across all nodes.",
        "counter",
        graph_labels,
        sum(node.errors for node in snapshot.nodes),
    )
    writer.add(
        "lmflow_graph_packets_in_total",
        "Total packets received by all nodes.",
        "counter",
        graph_labels,
        sum(node.packets_in for node in snapshot.nodes),
    )
    writer.add(
        "lmflow_graph_packets_out_total",
        "Total packets emitted by all nodes.",
        "counter",
        graph_labels,
        sum(node.packets_out for node in snapshot.nodes),
    )
    writer.add(
        "lmflow_graph_queue_depth",
        "Current queued packets across all nodes.",
        "gauge",
        graph_labels,
        sum(node.queued for node in snapshot.nodes),
    )
    writer.add(
        "lmflow_graph_peak_queue_depth",
        "Largest per-node peak queue depth in the graph.",
        "gauge",
        graph_labels,
        max((node.peak_queue_depth for node in snapshot.nodes), default=0),
    )
    writer.add(
        "lmflow_graph_process_seconds_total",
        "Total processing time across all nodes in seconds.",
        "counter",
        graph_labels,
        _seconds(sum(node.total_process_us for node in snapshot.nodes)),
    )

    for node in snapshot.nodes:
        labels = {
            "graph": snapshot.graph_label,
            "node": node.node_name,
            "kernel": node.kernel_name,
        }
        writer.add(
            "lmflow_node_running",
            "Whether the node is currently executing.",
            "gauge",
            labels,
            node.running,
        )
        writer.add(
            "lmflow_node_running_seconds",
            "Current execution duration in seconds.",
            "gauge",
            labels,
            _seconds(node.running_for_us),
        )
        writer.add(
            "lmflow_node_processed_total",
            "Total process invocations for the node.",
            "counter",
            labels,
            node.processed,
        )
        writer.add(
            "lmflow_node_errors_total",
            "Total process errors for the node.",
            "counter",
            labels,
            node.errors,
        )
        writer.add(
            "lmflow_node_packets_in_total",
            "Total packets received by the node.",
            "counter",
            labels,
            node.packets_in,
        )
        writer.add(
            "lmflow_node_packets_out_total",
            "Total packets emitted by the node.",
            "counter",
            labels,
            node.packets_out,
        )
        writer.add(
            "lmflow_node_process_seconds_total",
            "Total processing time for the node in seconds.",
            "counter",
            labels,
            _seconds(node.total_process_us),
        )
        writer.add(
            "lmflow_node_process_seconds_max",
            "Longest observed process invocation in seconds.",
            "gauge",
            labels,
            _seconds(node.max_process_us),
        )
        writer.add(
            "lmflow_node_queue_depth",
            "Current queued packets at the node.",
            "gauge",
            labels,
            node.queued,
        )
        writer.add(
            "lmflow_node_peak_queue_depth",
            "Peak queued packets at the node.",
            "gauge",
            labels,
            node.peak_queue_depth,
        )

    for queue in snapshot.input_queues:
        labels = {
            "graph": snapshot.graph_label,
            "node": queue.node_name,
            "port": queue.port_name,
            "producer": queue.producer_name,
        }
        writer.add(
            "lmflow_input_queue_depth",
            "Current queued packets at the input port.",
            "gauge",
            labels,
            queue.queued_packets,
        )
        writer.add(
            "lmflow_input_queue_capacity",
            "Configured packet capacity of the input port.",
            "gauge",
            labels,
            queue.packet_capacity,
        )
        writer.add(
            "lmflow_input_queue_queued_bytes",
            "Current queued payload bytes at the input port.",
            "gauge",
            labels,
            queue.queued_bytes,
        )
        writer.add(
            "lmflow_input_queue_reserved_packets",
            "Packets reserved by in-flight work at the input port.",
            "gauge",
            labels,
            queue.reserved_packets,
        )
        writer.add(
            "lmflow_input_queue_peak_packets",
            "Peak queued packets at the input port.",
            "gauge",
            labels,
            queue.peak_queued_packets,
        )
        writer.add(
            "lmflow_input_queue_peak_bytes",
            "Peak queued payload bytes at the input port.",
            "gauge",
            labels,
            queue.peak_queued_bytes,
        )
        writer.add(
            "lmflow_input_queue_blocked",
            "Whether the input port is currently backpressured.",
            "gauge",
            labels,
            queue.blocked,
        )
        writer.add(
            "lmflow_input_queue_blocked_seconds",
            "Current continuous backpressure duration in seconds.",
            "gauge",
            labels,
            _seconds(queue.blocked_for_us),
        )
        writer.add(
            "lmflow_input_queue_block_events_total",
            "Total backpressure episodes at the input port.",
            "counter",
            labels,
            queue.block_events,
        )
        writer.add(
            "lmflow_input_queue_blocked_seconds_total",
            "Cumulative backpressure duration in seconds.",
            "counter",
            labels,
            _seconds(queue.total_blocked_us),
        )

    return writer.render()


class PrometheusExporter:
    """Expose one graph through direct rendering or an HTTP scrape endpoint."""

    def __init__(self, graph: Graph, graph_label: str = "default") -> None:
        if not isinstance(graph_label, str):
            raise TypeError("graph_label must be a string")
        self.graph = graph
        self.graph_label = graph_label

    def render(self) -> str:
        """Capture and render the current graph statistics."""
        return render_prometheus(capture_graph(self.graph, self.graph_label))

    def start_http_server(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        shutdown_timeout: float = 5.0,
    ) -> "MetricsServer":
        """Start a background HTTP server serving GET /metrics.

        port=0 asks the operating system for a free port. The returned server
        must be stopped explicitly or used as a context manager. stop() waits
        up to shutdown_timeout seconds for in-flight scrapes to finish and
        raises TimeoutError if they do not; do not close the graph until
        stop() returns successfully.

        The default loopback bind is suitable for local scraping. A non-loopback
        bind exposes graph/node/kernel/producer names and runtime counters over
        unauthenticated, unencrypted HTTP. Use that mode only on a trusted
        network, restrict access with a firewall, or put the endpoint behind an
        authenticated TLS reverse proxy.
        """
        return MetricsServer(
            self, host=host, port=port, shutdown_timeout=shutdown_timeout
        )

    def serve(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        shutdown_timeout: float = 5.0,
    ) -> "MetricsServer":
        """Return a started server that also supports context management."""
        return self.start_http_server(
            host=host, port=port, shutdown_timeout=shutdown_timeout
        )


class _MetricsHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    allow_reuse_address = True

    def __init__(self, address, exporter: PrometheusExporter) -> None:
        self.exporter = exporter
        self._handlers_condition = threading.Condition()
        self._active_handlers = 0
        super().__init__(address, _MetricsRequestHandler)

    def process_request(self, request, client_address) -> None:
        with self._handlers_condition:
            self._active_handlers += 1
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._handler_finished()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._handler_finished()

    def _handler_finished(self) -> None:
        with self._handlers_condition:
            self._active_handlers -= 1
            self._handlers_condition.notify_all()

    def wait_for_handlers(self, timeout: float) -> bool:
        """Wait for active request handlers; return False on timeout."""
        deadline = time.monotonic() + timeout
        with self._handlers_condition:
            while self._active_handlers:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._handlers_condition.wait(remaining)
            return True


class _MetricsRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._handle_metrics()

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._handle_metrics()

    def _handle_metrics(self) -> None:
        if urlsplit(self.path).path != "/metrics":
            self.send_error(404, "Not Found")
            return

        try:
            body = self.server.exporter.render().encode("utf-8")
        except Exception as error:  # Keep scrape failures visible without killing the server.
            self.log_error("metrics capture failed: %s", error)
            body = b"metrics capture failed\n"
            self._send_response(503, "text/plain; charset=utf-8", body)
            return
        self._send_response(200, _PROMETHEUS_CONTENT_TYPE, body)

    def _send_response(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # Do not leave idle keep-alive handlers behind during shutdown.
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        # Scrapes must not produce unbounded access logs.
        pass


class MetricsServer:
    """Background HTTP server started by PrometheusExporter.

    Use as a context manager, or call stop() from a thread other than the
    server thread. stop is idempotent, closes the listening socket, and waits
    for in-flight request handlers to finish. If shutdown_timeout elapses it
    raises TimeoutError; the server remains stopped and a later stop() can
    wait again. Do not close the graph until stop() returns successfully.
    """

    def __init__(
        self,
        exporter: PrometheusExporter,
        host: str = "127.0.0.1",
        port: int = 0,
        shutdown_timeout: float = 5.0,
    ) -> None:
        port = operator.index(port)
        if not 0 <= port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        shutdown_timeout = float(shutdown_timeout)
        if not math.isfinite(shutdown_timeout) or shutdown_timeout < 0:
            raise ValueError("shutdown_timeout must be a finite non-negative number")
        self._shutdown_timeout = shutdown_timeout
        self._httpd = _MetricsHTTPServer((host, port), exporter)
        self._stop_lock = threading.Lock()
        self._shutdown_initiated = False
        self._stopped = False
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="lmflow-metrics",
            daemon=True,
        )
        try:
            self._thread.start()
        except BaseException:
            self._httpd.server_close()
            raise

    @property
    def address(self):
        """Bound (host, port) address, useful when port=0 was requested."""
        return self._httpd.server_address

    def stop(self) -> None:
        """Stop accepting scrapes and drain in-flight handlers; safe to call twice.

        Raises TimeoutError if a handler is still active after shutdown_timeout.
        In that case the listening socket is already closed, but callers must
        keep the graph alive and may call stop() again to continue waiting.
        """
        with self._stop_lock:
            if self._stopped:
                return
            if threading.current_thread() is self._thread:
                raise RuntimeError("MetricsServer.stop() must be called from another thread")
            if not self._shutdown_initiated:
                self._httpd.shutdown()
                self._httpd.server_close()
                self._thread.join()
                self._shutdown_initiated = True
            if not self._httpd.wait_for_handlers(self._shutdown_timeout):
                raise TimeoutError(
                    "metrics server still has in-flight requests after "
                    "{} seconds".format(self._shutdown_timeout)
                )
            self._stopped = True

    def __enter__(self) -> "MetricsServer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
