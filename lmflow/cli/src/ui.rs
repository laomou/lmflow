//! Read-only live HTTP diagnostics & DAG inspector server (`lmflow run --ui [addr]`).
//!
//! Zero async runtime, zero external CDN dependencies: built directly on
//! `std::net::TcpListener` with a single embedded HTML/SVG/JS frontend.
//!
//! Endpoints (strictly `GET` / `HEAD`; all mutating verbs return `405 Method Not Allowed`):
//! - `GET /`             — interactive zero-CDN live DAG & latency inspector
//! - `GET /api/snapshot` — live JSON snapshot of topology, latencies, queues, routes, executors
//! - `GET /api/trace`    — live Perfetto-compatible Chrome Trace JSON
//! - `GET /metrics`      — Prometheus text exposition v0.0.4

use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use lmflow::config::StatsLevel;
use lmflow::{Error, Graph, GraphDiagnosticsSnapshot, Result, State};
use serde_json::{json, Map, Value};

pub const DEFAULT_UI_ADDR: &str = "127.0.0.1:8080";
const INDEX_HTML: &str = include_str!("ui_index.html");
const MAX_REQUEST_LINE_BYTES: usize = 8192;
const MAX_HEADER_LINES: usize = 64;

/// Running background read-only HTTP inspector server tied to a single `Graph`.
pub struct UiServer {
    local_addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl UiServer {
    /// Normalize bind address (`:8080` -> `127.0.0.1:8080`), bind `TcpListener`
    /// immediately (fail-fast on invalid address or port-in-use), and start serving.
    pub fn start(
        graph: Arc<Graph>,
        graph_path: impl Into<String>,
        bind_addr: &str,
    ) -> Result<Self> {
        let normalized = normalize_bind_addr(bind_addr);
        let listener = TcpListener::bind(&normalized).map_err(|error| {
            Error::InvalidArg(format!("cannot bind --ui server on `{bind_addr}`: {error}"))
        })?;
        listener.set_nonblocking(true).map_err(|error| {
            Error::InvalidArg(format!(
                "cannot configure non-blocking --ui listener on `{bind_addr}`: {error}"
            ))
        })?;
        let local_addr = listener.local_addr().map_err(|error| {
            Error::InvalidArg(format!(
                "cannot inspect bound --ui address for `{bind_addr}`: {error}"
            ))
        })?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let graph_path = graph_path.into();

        let thread = thread::Builder::new()
            .name("lmflow-ui".into())
            .spawn(move || serve_loop(listener, graph, graph_path, stop_flag))
            .map_err(|error| {
                Error::InvalidArg(format!("cannot spawn --ui server thread: {error}"))
            })?;

        Ok(Self {
            local_addr,
            stop,
            thread: Some(thread),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn url(&self) -> String {
        match self.local_addr {
            SocketAddr::V4(addr) => format!("http://{addr}/"),
            SocketAddr::V6(addr) => format!("http://[{}]:{}/", addr.ip(), addr.port()),
        }
    }

    pub fn is_loopback(&self) -> bool {
        self.local_addr.ip().is_loopback()
    }

    fn shutdown_inner(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for UiServer {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

pub fn normalize_bind_addr(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(port) = trimmed.strip_prefix(':') {
        format!("127.0.0.1:{port}")
    } else {
        trimmed.to_string()
    }
}

fn serve_loop(listener: TcpListener, graph: Arc<Graph>, graph_path: String, stop: Arc<AtomicBool>) {
    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let _ = handle_connection(stream, &graph, &graph_path);
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

fn handle_connection(
    mut stream: TcpStream,
    graph: &Graph,
    graph_path: &str,
) -> std::io::Result<()> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 || request_line.len() > MAX_REQUEST_LINE_BYTES {
        return Ok(());
    }
    // Drain request headers cleanly up to blank line (bounded).
    let mut header_buf = String::new();
    for _ in 0..MAX_HEADER_LINES {
        header_buf.clear();
        let read = reader.read_line(&mut header_buf)?;
        if read == 0 || header_buf == "\r\n" || header_buf == "\n" {
            break;
        }
    }

    let mut parts = request_line.split_whitespace();
    let Some(method) = parts.next() else {
        return write_response(
            &mut stream,
            "400 Bad Request",
            "application/json; charset=utf-8",
            b"{\"error\":\"malformed HTTP request\"}",
            false,
            &[],
        );
    };
    let Some(raw_target) = parts.next() else {
        return write_response(
            &mut stream,
            "400 Bad Request",
            "application/json; charset=utf-8",
            b"{\"error\":\"malformed HTTP target\"}",
            false,
            &[],
        );
    };

    let head_only = match method {
        "GET" => false,
        "HEAD" => true,
        _ => {
            return write_response(
                &mut stream,
                "405 Method Not Allowed",
                "application/json; charset=utf-8",
                b"{\"error\":\"read-only inspector: only GET and HEAD are allowed\"}",
                false,
                &[("Allow", "GET, HEAD")],
            );
        }
    };

    let path = raw_target.split('?').next().unwrap_or(raw_target);
    match path {
        "/" | "/index.html" => write_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            INDEX_HTML.as_bytes(),
            head_only,
            &[("Cache-Control", "no-store")],
        ),
        "/api/snapshot" => {
            let snap = graph.diagnostics_snapshot();
            let body = snapshot_to_json(&snap, graph_path).to_string();
            write_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                body.as_bytes(),
                head_only,
                &[("Cache-Control", "no-store")],
            )
        }
        "/api/trace" => {
            let body = graph.to_chrome_trace();
            write_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                body.as_bytes(),
                head_only,
                &[
                    ("Cache-Control", "no-store"),
                    (
                        "Content-Disposition",
                        "attachment; filename=\"lmflow-trace.json\"",
                    ),
                ],
            )
        }
        "/metrics" => {
            let snap = graph.diagnostics_snapshot();
            let body = snapshot_to_prometheus(&snap);
            write_response(
                &mut stream,
                "200 OK",
                "text/plain; version=0.0.4; charset=utf-8",
                body.as_bytes(),
                head_only,
                &[("Cache-Control", "no-store")],
            )
        }
        _ => write_response(
            &mut stream,
            "404 Not Found",
            "application/json; charset=utf-8",
            b"{\"error\":\"not found\"}",
            head_only,
            &[],
        ),
    }
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
    extra_headers: &[(&str, &str)],
) -> std::io::Result<()> {
    let mut header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        header.push_str(k);
        header.push_str(": ");
        header.push_str(v);
        header.push_str("\r\n");
    }
    header.push_str("\r\n");
    stream.write_all(header.as_bytes())?;
    if !head_only {
        stream.write_all(body)?;
    }
    stream.flush()
}

fn state_name(state: State) -> &'static str {
    match state {
        State::Created => "created",
        State::Initialized => "initialized",
        State::Running => "running",
        State::Draining => "draining",
        State::Terminated => "terminated",
    }
}

fn state_code(state: State) -> i64 {
    state as i64
}

fn stats_level_name(level: StatsLevel) -> &'static str {
    match level {
        StatsLevel::Off => "off",
        StatsLevel::Basic => "basic",
        StatsLevel::Full => "full",
    }
}

pub fn snapshot_to_json(snap: &GraphDiagnosticsSnapshot, graph_path: &str) -> Value {
    let nodes: Vec<Value> = snap
        .nodes
        .iter()
        .map(|node| {
            let input_queues: Vec<Value> = node
                .input_queues
                .iter()
                .map(|q| {
                    json!({
                        "port_name": q.port_name,
                        "edge_name": q.edge_name,
                        "producer_name": q.producer_name,
                        "packet_capacity": q.packet_capacity,
                        "queued_packets": q.queued_packets,
                        "queued_bytes": q.queued_bytes,
                        "reserved_packets": q.reserved_packets,
                        "peak_queued_packets": q.peak_queued_packets,
                        "peak_queued_bytes": q.peak_queued_bytes,
                        "blocked": q.blocked,
                        "blocked_for_us": q.blocked_for_us,
                        "block_events": q.block_events,
                        "total_blocked_us": q.total_blocked_us,
                        "is_back_edge": q.is_back_edge,
                        "is_sticky": q.is_sticky,
                    })
                })
                .collect();
            let route = node.route.as_ref().map(|r| {
                let rules: Vec<Value> = r
                    .rules
                    .iter()
                    .map(|rule| {
                        let hit_rate = if rule.evaluated > 0 {
                            rule.matched as f64 / rule.evaluated as f64
                        } else {
                            0.0
                        };
                        json!({
                            "condition": rule.condition,
                            "output_port": rule.output_port,
                            "evaluated": rule.evaluated,
                            "matched": rule.matched,
                            "emitted": rule.emitted,
                            "hit_rate": hit_rate,
                        })
                    })
                    .collect();
                json!({
                    "mode": r.mode,
                    "default_emitted": r.default_emitted,
                    "unmatched": r.unmatched,
                    "dropped": r.dropped,
                    "errors": r.errors,
                    "missing_metadata": r.missing_metadata,
                    "evaluation_errors": r.evaluation_errors,
                    "rules": rules,
                })
            });
            json!({
                "index": node.index,
                "name": node.name,
                "kernel": node.kernel,
                "executor": node.executor,
                "running": node.running,
                "running_for_us": node.running_for_us,
                "processed": node.processed,
                "errors": node.errors,
                "packets_in": node.packets_in,
                "packets_out": node.packets_out,
                "total_process_us": node.total_process_us,
                "avg_process_us": node.avg_process_us,
                "max_process_us": node.max_process_us,
                "p50_process_us": node.p50_process_us,
                "p95_process_us": node.p95_process_us,
                "p99_process_us": node.p99_process_us,
                "queued": node.queued,
                "peak_queue_depth": node.peak_queue_depth,
                "cow_copies": node.cow_copies,
                "cow_bytes": node.cow_bytes,
                "input_queues": input_queues,
                "route": route,
            })
        })
        .collect();

    let edges: Vec<Value> = snap
        .edges
        .iter()
        .map(|edge| {
            let consumers: Vec<Value> = edge
                .consumers
                .iter()
                .map(|(node, port, back_edge, sticky)| {
                    json!({
                        "node": node,
                        "port": port,
                        "back_edge": back_edge,
                        "sticky": sticky,
                    })
                })
                .collect();
            json!({
                "name": edge.name,
                "producer": edge.producer,
                "consumers": consumers,
                "queued_packets": edge.queued_packets,
                "dropped_packets": edge.dropped_packets,
                "closed": edge.closed,
                "is_graph_input": edge.is_graph_input,
                "is_graph_output": edge.is_graph_output,
            })
        })
        .collect();

    let executors: Vec<Value> = snap
        .executors
        .iter()
        .map(|ex| {
            json!({
                "name": ex.name,
                "threads": ex.threads,
                "delegating": ex.delegating,
                "queued": ex.queued,
                "running": ex.running,
                "peak_queued": ex.peak_queued,
                "completed": ex.completed,
                "total_wait_us": ex.total_wait_us,
                "total_execution_us": ex.total_execution_us,
                "queued_for_us": ex.queued_for_us,
                "saturated": ex.saturated,
                "queued_nodes": ex.queued_nodes,
            })
        })
        .collect();

    let mut counters = Map::new();
    for (k, v) in &snap.counters {
        counters.insert(k.clone(), json!(v));
    }

    json!({
        "schema_version": 1,
        "read_only": true,
        "graph_path": graph_path,
        "state": state_name(snap.state),
        "uptime_us": snap.uptime_us,
        "stats_level": stats_level_name(snap.stats_level),
        "trace_capacity": snap.trace_capacity,
        "max_queued_packets": snap.max_queued_packets,
        "total_queued_packets": snap.total_queued_packets,
        "total_queued_bytes": snap.total_queued_bytes,
        "paused": snap.paused,
        "last_error": snap.last_error,
        "e2e": {
            "frames": snap.e2e.frames,
            "avg_us": snap.e2e.avg_us,
            "p50_us": snap.e2e.p50_us,
            "p95_us": snap.e2e.p95_us,
            "p99_us": snap.e2e.p99_us,
            "max_us": snap.e2e.max_us,
        },
        "nodes": nodes,
        "edges": edges,
        "executors": executors,
        "counters": counters,
    })
}

fn prom_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

/// Format Prometheus text exposition (v0.0.4), aligned with `lmflow.metrics`
/// metric naming (`lmflow_graph_*`, `lmflow_node_*`, `lmflow_input_queue_*`).
pub fn snapshot_to_prometheus(snap: &GraphDiagnosticsSnapshot) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(4096);

    let _ = writeln!(out, "# HELP lmflow_graph_state Current LMFlow graph lifecycle state code (0=created,1=initialized,2=running,3=draining,4=terminated).");
    let _ = writeln!(out, "# TYPE lmflow_graph_state gauge");
    let _ = writeln!(out, "lmflow_graph_state {}", state_code(snap.state));

    let _ = writeln!(
        out,
        "# HELP lmflow_graph_node_count Number of nodes in the graph."
    );
    let _ = writeln!(out, "# TYPE lmflow_graph_node_count gauge");
    let _ = writeln!(out, "lmflow_graph_node_count {}", snap.nodes.len());

    let _ = writeln!(
        out,
        "# HELP lmflow_graph_queued_packets Total queued packets across the graph."
    );
    let _ = writeln!(out, "# TYPE lmflow_graph_queued_packets gauge");
    let _ = writeln!(
        out,
        "lmflow_graph_queued_packets {}",
        snap.total_queued_packets
    );

    let _ = writeln!(
        out,
        "# HELP lmflow_graph_queued_bytes Total queued payload bytes across the graph."
    );
    let _ = writeln!(out, "# TYPE lmflow_graph_queued_bytes gauge");
    let _ = writeln!(out, "lmflow_graph_queued_bytes {}", snap.total_queued_bytes);

    let _ = writeln!(
        out,
        "# HELP lmflow_graph_has_error 1 if the graph recorded a fatal error, else 0."
    );
    let _ = writeln!(out, "# TYPE lmflow_graph_has_error gauge");
    let _ = writeln!(
        out,
        "lmflow_graph_has_error {}",
        if snap.last_error.is_some() { 1 } else { 0 }
    );

    if !snap.nodes.is_empty() {
        let _ = writeln!(
            out,
            "# HELP lmflow_node_processed_total Total invocations processed by node."
        );
        let _ = writeln!(out, "# TYPE lmflow_node_processed_total counter");
        for n in &snap.nodes {
            let _ = writeln!(
                out,
                "lmflow_node_processed_total{{node=\"{}\",kernel=\"{}\"}} {}",
                prom_escape(&n.name),
                prom_escape(&n.kernel),
                n.processed
            );
        }

        let _ = writeln!(
            out,
            "# HELP lmflow_node_errors_total Total kernel errors recorded by node."
        );
        let _ = writeln!(out, "# TYPE lmflow_node_errors_total counter");
        for n in &snap.nodes {
            let _ = writeln!(
                out,
                "lmflow_node_errors_total{{node=\"{}\",kernel=\"{}\"}} {}",
                prom_escape(&n.name),
                prom_escape(&n.kernel),
                n.errors
            );
        }

        let _ = writeln!(
            out,
            "# HELP lmflow_node_packets_in_total Total packets consumed by node."
        );
        let _ = writeln!(out, "# TYPE lmflow_node_packets_in_total counter");
        for n in &snap.nodes {
            let _ = writeln!(
                out,
                "lmflow_node_packets_in_total{{node=\"{}\",kernel=\"{}\"}} {}",
                prom_escape(&n.name),
                prom_escape(&n.kernel),
                n.packets_in
            );
        }

        let _ = writeln!(
            out,
            "# HELP lmflow_node_packets_out_total Total packets emitted by node."
        );
        let _ = writeln!(out, "# TYPE lmflow_node_packets_out_total counter");
        for n in &snap.nodes {
            let _ = writeln!(
                out,
                "lmflow_node_packets_out_total{{node=\"{}\",kernel=\"{}\"}} {}",
                prom_escape(&n.name),
                prom_escape(&n.kernel),
                n.packets_out
            );
        }

        let _ = writeln!(out, "# HELP lmflow_node_process_duration_seconds_total Cumulative processing time in seconds.");
        let _ = writeln!(
            out,
            "# TYPE lmflow_node_process_duration_seconds_total counter"
        );
        for n in &snap.nodes {
            let _ = writeln!(
                out,
                "lmflow_node_process_duration_seconds_total{{node=\"{}\",kernel=\"{}\"}} {:.6}",
                prom_escape(&n.name),
                prom_escape(&n.kernel),
                n.total_process_us.max(0) as f64 / 1_000_000.0
            );
        }

        let _ = writeln!(
            out,
            "# HELP lmflow_node_process_p95_seconds Approximate p95 processing latency in seconds."
        );
        let _ = writeln!(out, "# TYPE lmflow_node_process_p95_seconds gauge");
        for n in &snap.nodes {
            if let Some(p95) = n.p95_process_us {
                let _ = writeln!(
                    out,
                    "lmflow_node_process_p95_seconds{{node=\"{}\",kernel=\"{}\"}} {:.6}",
                    prom_escape(&n.name),
                    prom_escape(&n.kernel),
                    p95 as f64 / 1_000_000.0
                );
            }
        }

        let _ = writeln!(
            out,
            "# HELP lmflow_node_queued_packets Current queued packets across node inputs."
        );
        let _ = writeln!(out, "# TYPE lmflow_node_queued_packets gauge");
        for n in &snap.nodes {
            let _ = writeln!(
                out,
                "lmflow_node_queued_packets{{node=\"{}\",kernel=\"{}\"}} {}",
                prom_escape(&n.name),
                prom_escape(&n.kernel),
                n.queued
            );
        }
    }

    let has_queues = snap.nodes.iter().any(|n| !n.input_queues.is_empty());
    if has_queues {
        let _ = writeln!(
            out,
            "# HELP lmflow_input_queue_packets Current queued packets on node input port."
        );
        let _ = writeln!(out, "# TYPE lmflow_input_queue_packets gauge");
        for n in &snap.nodes {
            for q in &n.input_queues {
                let _ = writeln!(
                    out,
                    "lmflow_input_queue_packets{{node=\"{}\",port=\"{}\"}} {}",
                    prom_escape(&n.name),
                    prom_escape(&q.port_name),
                    q.queued_packets
                );
            }
        }

        let _ = writeln!(out, "# HELP lmflow_input_queue_block_events_total Cumulative backpressure block events on input port.");
        let _ = writeln!(out, "# TYPE lmflow_input_queue_block_events_total counter");
        for n in &snap.nodes {
            for q in &n.input_queues {
                let _ = writeln!(
                    out,
                    "lmflow_input_queue_block_events_total{{node=\"{}\",port=\"{}\"}} {}",
                    prom_escape(&n.name),
                    prom_escape(&q.port_name),
                    q.block_events
                );
            }
        }
    }

    if !snap.edges.is_empty() {
        let _ = writeln!(
            out,
            "# HELP lmflow_edge_dropped_packets_total Cumulative dropped packets on edge."
        );
        let _ = writeln!(out, "# TYPE lmflow_edge_dropped_packets_total counter");
        for e in &snap.edges {
            let _ = writeln!(
                out,
                "lmflow_edge_dropped_packets_total{{edge=\"{}\"}} {}",
                prom_escape(&e.name),
                e.dropped_packets
            );
        }
    }

    if !snap.executors.is_empty() {
        let _ = writeln!(
            out,
            "# HELP lmflow_executor_queued_tasks Currently queued tasks on executor."
        );
        let _ = writeln!(out, "# TYPE lmflow_executor_queued_tasks gauge");
        for ex in &snap.executors {
            let _ = writeln!(
                out,
                "lmflow_executor_queued_tasks{{executor=\"{}\"}} {}",
                prom_escape(&ex.name),
                ex.queued
            );
        }
    }

    if !snap.counters.is_empty() {
        let _ = writeln!(
            out,
            "# HELP lmflow_counter Kernel-reported custom counter value."
        );
        let _ = writeln!(out, "# TYPE lmflow_counter gauge");
        for (name, value) in &snap.counters {
            let _ = writeln!(
                out,
                "lmflow_counter{{counter=\"{}\"}} {}",
                prom_escape(name),
                value
            );
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_bind_addr_handles_port_shorthand() {
        assert_eq!(normalize_bind_addr(":8080"), "127.0.0.1:8080");
        assert_eq!(normalize_bind_addr(" 127.0.0.1:9090 "), "127.0.0.1:9090");
        assert_eq!(normalize_bind_addr("[::1]:8080"), "[::1]:8080");
    }

    #[test]
    fn embedded_html_has_no_external_cdn_links() {
        assert!(
            !INDEX_HTML.contains("http://"),
            "HTML must not load external HTTP assets"
        );
        assert!(
            !INDEX_HTML.contains("https://"),
            "HTML must not load external HTTPS/CDN assets"
        );
        assert!(INDEX_HTML.contains("/api/snapshot"));
        assert!(INDEX_HTML.contains("/api/trace"));
        assert!(INDEX_HTML.contains("/metrics"));
    }
}
