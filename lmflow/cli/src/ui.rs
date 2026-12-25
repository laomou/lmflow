//! Live HTTP diagnostics & DAG inspector server (`lmflow run --ui [addr]`),
//! with an explicit opt-in live control panel (`--ui-control`).
//!
//! Zero async runtime, zero external CDN dependencies: built directly on
//! `std::net::TcpListener` with a single embedded HTML/SVG/JS frontend.
//!
//! Default read-only endpoints (`--ui`; all mutating verbs return `405 Method Not Allowed`):
//! - `GET /`                         — interactive zero-CDN live DAG & latency inspector
//! - `GET /api/snapshot`             — live JSON snapshot of topology, latencies, queues, routes, executors
//! - `GET /api/trace`                — live Perfetto-compatible Chrome Trace JSON
//! - `GET /metrics`                  — Prometheus text exposition v0.0.4
//!
//! Read-only live preview endpoints (auto-enabled on loopback; opt-in via `--ui-preview` on non-loopback):
//! - `GET /api/preview/<node>/stream` — bounded MJPEG relay for `MjpegHttpSink`
//! - `GET /api/preview/<node>/frame`  — latest JPEG/PNG/WebP/BMP/GIF frame for `MjpegHttpSink`, `ImageRead`, `ImageWrite`
//! - `GET /api/preview/<node>/text`   — live JSONL/text tail for `TextStreamSink`, `TranscriptSink`, `OnnxJsonSink`
//! - `GET /api/preview/<node>/audio`  — range-capable WAV audio for `WavAudioSink`, `WavAudioSource`, `AudioPlaybackSink`, `AudioCaptureSource`
//!
//! Opt-in live control endpoints (`--ui-control`, loopback by default or Bearer-protected):
//! - `GET /api/nodes/<name>/options` — active options JSON, version, pending/applied/rejected stats
//! - `POST /api/nodes/<name>/options` — apply live merge-patch / replace update with optional `effective_ts`

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use lmflow::config::StatsLevel;
use lmflow::{
    Error, Graph, GraphDiagnosticsSnapshot, NodeOptionsStatus, OptionsUpdateMode, Result, State,
    Timestamp,
};
use serde_json::{json, Map, Value};

use crate::ui_preview::{
    self, capture_final_mjpeg_frames, discover_preview_sources_from_graph, handle_preview_request,
    merge_preview_sources, parse_preview_path, reap_finished_threads, PreviewSource,
};

pub const DEFAULT_UI_ADDR: &str = "127.0.0.1:8080";
const INDEX_HTML: &str = include_str!("ui_index.html");
const MAX_REQUEST_LINE_BYTES: usize = 8192;
const MAX_HEADER_LINES: usize = 64;
const MAX_HEADER_LINE_BYTES: usize = 8192;
const MAX_REQUEST_BODY_BYTES: usize = 1_048_576;
const MAX_WAIT_MS: u64 = 1000;

/// Configuration for `UiServer`. Defaults to strictly read-only mode.
#[derive(Debug, Clone, Default)]
pub struct UiServerOptions {
    /// Enable live control-plane endpoints (`GET/POST /api/nodes/<name>/options`).
    pub control_enabled: bool,
    /// Optional Bearer token required on control endpoints. Mandatory when
    /// `control_enabled` is true on a non-loopback bind address.
    pub control_token: Option<String>,
    /// Explicit live-preview override:
    /// - `None`: auto-enabled on loopback binds, disabled on non-loopback binds
    /// - `Some(true)`: force-enabled (`--ui-preview`)
    /// - `Some(false)`: force-disabled (`--no-ui-preview`)
    pub preview_enabled: Option<bool>,
    /// Optional pre-discovered preview sources (e.g. including fused `block` stages).
    /// Merged automatically with graph-level discovery.
    pub preview_sources: Vec<PreviewSource>,
}

#[derive(Debug, Clone)]
struct ServerConfig {
    graph_path: String,
    local_addr: SocketAddr,
    control_enabled: bool,
    control_token: Option<String>,
    preview_enabled: bool,
    preview_disabled_reason: Option<&'static str>,
    preview_sources: Arc<Vec<PreviewSource>>,
    active_preview_streams: Arc<AtomicUsize>,
}

/// Running background HTTP inspector (and optional live control/preview) server tied to a single `Graph`.
pub struct UiServer {
    local_addr: SocketAddr,
    control_enabled: bool,
    control_auth_required: bool,
    preview_enabled: bool,
    preview_sources: Arc<Vec<PreviewSource>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl UiServer {
    /// Normalize bind address (`:8080` -> `127.0.0.1:8080`), bind `TcpListener`
    /// immediately (fail-fast on invalid address or port-in-use), and start serving
    /// in strictly read-only mode.
    #[allow(dead_code)]
    pub fn start(
        graph: Arc<Graph>,
        graph_path: impl Into<String>,
        bind_addr: &str,
    ) -> Result<Self> {
        Self::start_with_options(graph, graph_path, bind_addr, UiServerOptions::default())
    }

    /// Start the HTTP inspector with explicit read-only / live-control options.
    pub fn start_with_options(
        graph: Arc<Graph>,
        graph_path: impl Into<String>,
        bind_addr: &str,
        options: UiServerOptions,
    ) -> Result<Self> {
        let control_token = match options.control_token {
            Some(token) => {
                let trimmed = token.trim();
                if trimmed.is_empty() {
                    return Err(Error::InvalidArg(
                        "--ui-control-token must not be empty".into(),
                    ));
                }
                Some(trimmed.to_string())
            }
            None => None,
        };
        if !options.control_enabled && control_token.is_some() {
            return Err(Error::InvalidArg(
                "--ui-control-token requires --ui-control".into(),
            ));
        }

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

        if options.control_enabled && !local_addr.ip().is_loopback() && control_token.is_none() {
            return Err(Error::InvalidArg(format!(
                "refusing --ui-control on non-loopback address {local_addr}; bind to loopback (127.0.0.1 or [::1]) or pass --ui-control-token / LMFLOW_UI_CONTROL_TOKEN"
            )));
        }

        let control_auth_required = options.control_enabled && control_token.is_some();
        let is_loopback = local_addr.ip().is_loopback();
        let (preview_enabled, preview_disabled_reason) = match options.preview_enabled {
            Some(true) => (true, None),
            Some(false) => (false, Some("flag")),
            None if is_loopback => (true, None),
            None => (false, Some("non_loopback")),
        };
        let discovered_from_graph = discover_preview_sources_from_graph(&graph);
        let preview_sources = Arc::new(merge_preview_sources(
            options.preview_sources,
            discovered_from_graph,
        ));
        let config = ServerConfig {
            graph_path: graph_path.into(),
            local_addr,
            control_enabled: options.control_enabled,
            control_token,
            preview_enabled,
            preview_disabled_reason,
            preview_sources: Arc::clone(&preview_sources),
            active_preview_streams: Arc::new(AtomicUsize::new(0)),
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let thread = thread::Builder::new()
            .name("lmflow-ui".into())
            .spawn(move || serve_loop(listener, graph, config, stop_flag))
            .map_err(|error| {
                Error::InvalidArg(format!("cannot spawn --ui server thread: {error}"))
            })?;

        Ok(Self {
            local_addr,
            control_enabled: options.control_enabled,
            control_auth_required,
            preview_enabled,
            preview_sources,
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

    pub fn control_enabled(&self) -> bool {
        self.control_enabled
    }

    pub fn control_auth_required(&self) -> bool {
        self.control_auth_required
    }

    pub fn preview_enabled(&self) -> bool {
        self.preview_enabled
    }

    pub fn preview_sources(&self) -> &[PreviewSource] {
        &self.preview_sources
    }

    /// Snapshot latest frames from any live `MjpegHttpSink` sources before shutdown
    /// tears down their HTTP listeners (used by `--ui-keep-open`).
    pub fn capture_final_preview_frames(&self) {
        if self.preview_enabled {
            capture_final_mjpeg_frames(&self.preview_sources);
        }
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

fn serve_loop(
    listener: TcpListener,
    graph: Arc<Graph>,
    config: ServerConfig,
    stop: Arc<AtomicBool>,
) {
    let mut relay_threads: Vec<JoinHandle<()>> = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        reap_finished_threads(&mut relay_threads);
        match listener.accept() {
            Ok((stream, _peer)) => {
                if let Ok(Some(handle)) = handle_connection(stream, &graph, &config, &stop) {
                    relay_threads.push(handle);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(20));
            }
        }
    }
    for handle in relay_threads {
        let _ = handle.join();
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_bearer_auth(headers: &BTreeMap<String, String>, expected_token: &str) -> bool {
    let Some(auth) = headers.get("authorization") else {
        return false;
    };
    let trimmed = auth.trim();
    let Some((scheme, token)) = trimmed.split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return false;
    }
    constant_time_eq(token.trim().as_bytes(), expected_token.as_bytes())
}

fn is_origin_allowed(headers: &BTreeMap<String, String>, local_addr: SocketAddr) -> bool {
    let Some(origin) = headers.get("origin") else {
        // Non-browser HTTP clients (curl, tests, native tools) omit Origin.
        return true;
    };
    let origin = origin.trim();
    let Some(authority) = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("HTTP://"))
    else {
        return false;
    };
    let authority = authority.strip_suffix('/').unwrap_or(authority);
    if authority.is_empty() || authority.contains('/') {
        return false;
    }
    let port = local_addr.port();
    if local_addr.ip().is_loopback() {
        let lower = authority.to_ascii_lowercase();
        return lower == format!("127.0.0.1:{port}")
            || lower == format!("localhost:{port}")
            || lower == format!("[::1]:{port}");
    }
    // Non-loopback bindings also require Bearer authentication; ensure Origin
    // matches the requested Host header when browsers submit requests.
    match headers.get("host") {
        Some(host) => authority.eq_ignore_ascii_case(host.trim()),
        None => false,
    }
}

pub(crate) fn percent_decode(raw: &str) -> std::result::Result<String, String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("incomplete percent-encoding in URL path".into());
            }
            let hi = (bytes[i + 1] as char)
                .to_digit(16)
                .ok_or_else(|| "invalid hex digit in URL percent-encoding".to_string())?;
            let lo = (bytes[i + 2] as char)
                .to_digit(16)
                .ok_or_else(|| "invalid hex digit in URL percent-encoding".to_string())?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "node name in URL path is not valid UTF-8".into())
}

fn parse_node_options_path(path: &str) -> Option<std::result::Result<String, String>> {
    let rest = path.strip_prefix("/api/nodes/")?;
    let raw_name = rest.strip_suffix("/options")?;
    if raw_name.is_empty() {
        return Some(Err(
            "node name in `/api/nodes/<name>/options` must not be empty".into(),
        ));
    }
    match percent_decode(raw_name) {
        Ok(decoded) if decoded.trim().is_empty() => Some(Err(
            "node name in `/api/nodes/<name>/options` must not be empty".into(),
        )),
        other => Some(other),
    }
}

fn read_request_body(
    reader: &mut BufReader<TcpStream>,
    headers: &BTreeMap<String, String>,
) -> std::result::Result<Vec<u8>, (&'static str, String)> {
    if let Some(te) = headers.get("transfer-encoding") {
        if te.to_ascii_lowercase().contains("chunked") {
            return Err((
                "400 Bad Request",
                "chunked transfer-encoding is not supported; send Content-Length".into(),
            ));
        }
    }
    let Some(raw_len) = headers.get("content-length") else {
        return Err((
            "411 Length Required",
            "POST requests require a Content-Length header".into(),
        ));
    };
    let len: usize = raw_len
        .trim()
        .parse()
        .map_err(|_| ("400 Bad Request", "invalid Content-Length header".into()))?;
    if len > MAX_REQUEST_BODY_BYTES {
        return Err((
            "413 Payload Too Large",
            format!("request body exceeds maximum size of {MAX_REQUEST_BODY_BYTES} bytes"),
        ));
    }
    let mut body = vec![0u8; len];
    if len > 0 {
        reader.read_exact(&mut body).map_err(|err| {
            (
                "400 Bad Request",
                format!("failed reading request body: {err}"),
            )
        })?;
    }
    Ok(body)
}

fn parse_json_or_empty(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| json!({}))
}

fn status_payload(
    graph: &Graph,
    node_name: &str,
    st: &NodeOptionsStatus,
    extra: Option<(&str, u64)>,
) -> Value {
    let mut obj = Map::new();
    obj.insert("ok".into(), json!(true));
    obj.insert("node".into(), json!(node_name));
    if let Some((status_label, target_version)) = extra {
        obj.insert("status".into(), json!(status_label));
        obj.insert("target_version".into(), json!(target_version));
        obj.insert("active_version".into(), json!(st.version));
    }
    obj.insert("version".into(), json!(st.version));
    obj.insert("options".into(), parse_json_or_empty(&st.json));
    obj.insert("pending_updates".into(), json!(st.pending_updates));
    obj.insert("applied_updates".into(), json!(st.applied_updates));
    obj.insert("rejected_updates".into(), json!(st.rejected_updates));
    obj.insert(
        "last_rejected_version".into(),
        json!(st.last_rejected_version),
    );
    obj.insert(
        "last_rejection_error".into(),
        json!(st.last_rejection_error),
    );
    obj.insert("is_route".into(), json!(graph.is_route_node(node_name)));
    if let Some(ports) = graph.node_output_ports(node_name) {
        obj.insert("output_ports".into(), json!(ports));
    }
    Value::Object(obj)
}

fn error_http_status(err: &Error) -> &'static str {
    match err {
        Error::NotFound(_) => "404 Not Found",
        Error::InvalidArg(_) => "400 Bad Request",
        Error::State(_) => "409 Conflict",
        _ => "500 Internal Server Error",
    }
}

fn control_error_payload(graph: &Graph, node_name: &str, err: &Error) -> Value {
    let mut obj = Map::new();
    obj.insert("ok".into(), json!(false));
    obj.insert("status".into(), json!("rejected"));
    obj.insert("node".into(), json!(node_name));
    obj.insert("code".into(), json!(err.code()));
    obj.insert("error".into(), json!(err.to_string()));
    if let Some(stages) = graph.block_stage_names(node_name) {
        obj.insert("block_stages".into(), json!(stages));
    } else if let Ok(st) = graph.node_options_status(node_name) {
        obj.insert("active_version".into(), json!(st.version));
        obj.insert("version".into(), json!(st.version));
        obj.insert("options".into(), parse_json_or_empty(&st.json));
    }
    Value::Object(obj)
}

fn handle_get_node_options(
    stream: &mut TcpStream,
    graph: &Graph,
    node_name: &str,
    head_only: bool,
) -> std::io::Result<()> {
    match graph.node_options_status(node_name) {
        Ok(st) => {
            let body = status_payload(graph, node_name, &st, None).to_string();
            write_response(
                stream,
                "200 OK",
                "application/json; charset=utf-8",
                body.as_bytes(),
                head_only,
                &[("Cache-Control", "no-store")],
            )
        }
        Err(err) => {
            let body = control_error_payload(graph, node_name, &err).to_string();
            write_response(
                stream,
                error_http_status(&err),
                "application/json; charset=utf-8",
                body.as_bytes(),
                head_only,
                &[("Cache-Control", "no-store")],
            )
        }
    }
}

struct ParsedOptionsRequest {
    options_json: String,
    mode: OptionsUpdateMode,
    effective_ts: Option<Timestamp>,
    wait_ms: u64,
}

fn parse_options_post_body(body: &[u8]) -> std::result::Result<ParsedOptionsRequest, String> {
    let value: Value =
        serde_json::from_slice(body).map_err(|err| format!("invalid JSON body: {err}"))?;
    let Some(obj) = value.as_object() else {
        return Err("request body must be a JSON object".into());
    };
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "options" | "mode" | "effective_ts" | "wait_ms"
        ) {
            return Err(format!(
                "unknown field `{key}`; expected `options`, `mode`, `effective_ts`, or `wait_ms`"
            ));
        }
    }
    let Some(options_val) = obj.get("options") else {
        return Err("missing required field `options` (JSON object)".into());
    };
    if !options_val.is_object() {
        return Err("field `options` must be a JSON object ({...})".into());
    }
    let options_json = serde_json::to_string(options_val)
        .map_err(|err| format!("failed serializing `options`: {err}"))?;

    let mode = match obj.get("mode") {
        None | Some(Value::Null) => OptionsUpdateMode::MergePatch,
        Some(Value::String(s)) => match s.as_str() {
            "merge_patch" | "merge" => OptionsUpdateMode::MergePatch,
            "replace" => OptionsUpdateMode::Replace,
            other => {
                return Err(format!(
                    "invalid `mode` `{other}`; expected `merge_patch` or `replace`"
                ));
            }
        },
        Some(Value::Number(n)) => match n.as_u64() {
            Some(0) => OptionsUpdateMode::MergePatch,
            Some(1) => OptionsUpdateMode::Replace,
            _ => {
                return Err(
                    "invalid numeric `mode`; expected 0 (merge_patch) or 1 (replace)".into(),
                );
            }
        },
        Some(_) => {
            return Err("field `mode` must be a string (`merge_patch`|`replace`) or 0/1".into());
        }
    };

    let effective_ts = match obj.get("effective_ts") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => {
            let raw = n.as_i64().ok_or_else(|| {
                "field `effective_ts` must be a signed 64-bit integer".to_string()
            })?;
            if raw == i64::MIN {
                return Err("field `effective_ts` must not be i64::MIN (unset sentinel)".into());
            }
            Some(Timestamp(raw))
        }
        Some(_) => return Err("field `effective_ts` must be an integer or null".into()),
    };

    let wait_ms = match obj.get("wait_ms") {
        None | Some(Value::Null) => 0,
        Some(Value::Number(n)) => n
            .as_u64()
            .ok_or_else(|| "field `wait_ms` must be a non-negative integer".to_string())?
            .min(MAX_WAIT_MS),
        Some(_) => return Err("field `wait_ms` must be a non-negative integer".into()),
    };

    Ok(ParsedOptionsRequest {
        options_json,
        mode,
        effective_ts,
        wait_ms,
    })
}

fn handle_post_node_options(
    stream: &mut TcpStream,
    graph: &Graph,
    node_name: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let parsed = match parse_options_post_body(body) {
        Ok(p) => p,
        Err(msg) => {
            let err = Error::InvalidArg(msg);
            let payload = control_error_payload(graph, node_name, &err).to_string();
            return write_response(
                stream,
                "400 Bad Request",
                "application/json; charset=utf-8",
                payload.as_bytes(),
                false,
                &[("Cache-Control", "no-store")],
            );
        }
    };

    let target_version = match graph.update_node_options_ex(
        node_name,
        &parsed.options_json,
        parsed.mode,
        parsed.effective_ts,
    ) {
        Ok(ver) => ver,
        Err(err) => {
            let payload = control_error_payload(graph, node_name, &err).to_string();
            return write_response(
                stream,
                error_http_status(&err),
                "application/json; charset=utf-8",
                payload.as_bytes(),
                false,
                &[("Cache-Control", "no-store")],
            );
        }
    };

    if parsed.wait_ms > 0 && parsed.effective_ts.is_none() {
        let deadline = Instant::now() + Duration::from_millis(parsed.wait_ms);
        while Instant::now() < deadline {
            if let Ok(st) = graph.node_options_status(node_name) {
                if st.version >= target_version
                    || st.last_rejected_version == Some(target_version)
                    || graph.state() == State::Terminated
                {
                    break;
                }
            } else {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    let st = match graph.node_options_status(node_name) {
        Ok(st) => st,
        Err(err) => {
            let payload = control_error_payload(graph, node_name, &err).to_string();
            return write_response(
                stream,
                error_http_status(&err),
                "application/json; charset=utf-8",
                payload.as_bytes(),
                false,
                &[("Cache-Control", "no-store")],
            );
        }
    };

    if st.last_rejected_version == Some(target_version) && st.version < target_version {
        let mut payload =
            status_payload(graph, node_name, &st, Some(("rolled_back", target_version)));
        if let Some(map) = payload.as_object_mut() {
            map.insert("ok".into(), json!(false));
            map.insert(
                "error".into(),
                json!(st
                    .last_rejection_error
                    .as_deref()
                    .unwrap_or("options update rejected by kernel and rolled back")),
            );
        }
        return write_response(
            stream,
            "422 Unprocessable Entity",
            "application/json; charset=utf-8",
            payload.to_string().as_bytes(),
            false,
            &[("Cache-Control", "no-store")],
        );
    }

    let status_label = if st.version >= target_version {
        "applied"
    } else if parsed.effective_ts.is_some() {
        "scheduled"
    } else {
        "queued"
    };
    let payload = status_payload(graph, node_name, &st, Some((status_label, target_version)));
    write_response(
        stream,
        "200 OK",
        "application/json; charset=utf-8",
        payload.to_string().as_bytes(),
        false,
        &[("Cache-Control", "no-store")],
    )
}

fn handle_connection(
    mut stream: TcpStream,
    graph: &Graph,
    config: &ServerConfig,
    stop: &Arc<AtomicBool>,
) -> std::io::Result<Option<JoinHandle<()>>> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 || request_line.len() > MAX_REQUEST_LINE_BYTES {
        return Ok(None);
    }

    // Parse request headers up to blank line (bounded).
    let mut headers = BTreeMap::new();
    let mut header_buf = String::new();
    for _ in 0..MAX_HEADER_LINES {
        header_buf.clear();
        let read = reader.read_line(&mut header_buf)?;
        if read == 0 || header_buf == "\r\n" || header_buf == "\n" {
            break;
        }
        if header_buf.len() > MAX_HEADER_LINE_BYTES {
            return write_response(
                &mut stream,
                "431 Request Header Fields Too Large",
                "application/json; charset=utf-8",
                b"{\"error\":\"request header line too large\"}",
                false,
                &[],
            )
            .map(|()| None);
        }
        if let Some((name, val)) = header_buf.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), val.trim().to_string());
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
        )
        .map(|()| None);
    };
    let Some(raw_target) = parts.next() else {
        return write_response(
            &mut stream,
            "400 Bad Request",
            "application/json; charset=utf-8",
            b"{\"error\":\"malformed HTTP target\"}",
            false,
            &[],
        )
        .map(|()| None);
    };

    // Strict read-only guardrail: reject every non-GET/HEAD method before routing.
    if !config.control_enabled && !matches!(method, "GET" | "HEAD") {
        return write_response(
            &mut stream,
            "405 Method Not Allowed",
            "application/json; charset=utf-8",
            b"{\"error\":\"read-only inspector: only GET and HEAD are allowed\"}",
            false,
            &[("Allow", "GET, HEAD")],
        )
        .map(|()| None);
    }

    if !matches!(method, "GET" | "HEAD" | "POST") {
        return write_response(
            &mut stream,
            "405 Method Not Allowed",
            "application/json; charset=utf-8",
            b"{\"error\":\"method not allowed\"}",
            false,
            &[("Allow", "GET, HEAD, POST")],
        )
        .map(|()| None);
    }

    let head_only = method == "HEAD";
    let path = raw_target.split('?').next().unwrap_or(raw_target);

    if let Some(parsed_node) = parse_node_options_path(path) {
        if !config.control_enabled {
            return write_response(
                &mut stream,
                "403 Forbidden",
                "application/json; charset=utf-8",
                b"{\"error\":\"live control endpoints are disabled; restart with --ui-control\"}",
                head_only,
                &[("Cache-Control", "no-store")],
            )
            .map(|()| None);
        }
        if method == "POST" && !is_origin_allowed(&headers, config.local_addr) {
            return write_response(
                &mut stream,
                "403 Forbidden",
                "application/json; charset=utf-8",
                b"{\"ok\":false,\"error\":\"cross-origin control request rejected\"}",
                false,
                &[("Cache-Control", "no-store")],
            )
            .map(|()| None);
        }
        if let Some(expected_token) = config.control_token.as_deref() {
            if !check_bearer_auth(&headers, expected_token) {
                return write_response(
                    &mut stream,
                    "401 Unauthorized",
                    "application/json; charset=utf-8",
                    b"{\"ok\":false,\"error\":\"unauthorized: missing or invalid bearer token\"}",
                    head_only,
                    &[
                        ("Cache-Control", "no-store"),
                        ("WWW-Authenticate", "Bearer realm=\"lmflow-ui-control\""),
                    ],
                )
                .map(|()| None);
            }
        }
        let node_name = match parsed_node {
            Ok(name) => name,
            Err(msg) => {
                let body = json!({ "ok": false, "error": msg }).to_string();
                return write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json; charset=utf-8",
                    body.as_bytes(),
                    head_only,
                    &[("Cache-Control", "no-store")],
                )
                .map(|()| None);
            }
        };
        return match method {
            "GET" | "HEAD" => handle_get_node_options(&mut stream, graph, &node_name, head_only),
            "POST" => match read_request_body(&mut reader, &headers) {
                Ok(body) => handle_post_node_options(&mut stream, graph, &node_name, &body),
                Err((status, msg)) => {
                    let body = json!({ "ok": false, "error": msg }).to_string();
                    write_response(
                        &mut stream,
                        status,
                        "application/json; charset=utf-8",
                        body.as_bytes(),
                        false,
                        &[("Cache-Control", "no-store")],
                    )
                }
            },
            _ => unreachable!(),
        }
        .map(|()| None);
    }

    if method == "POST" {
        return write_response(
            &mut stream,
            "405 Method Not Allowed",
            "application/json; charset=utf-8",
            b"{\"error\":\"endpoint only accepts GET and HEAD\"}",
            false,
            &[("Allow", "GET, HEAD")],
        )
        .map(|()| None);
    }

    if let Some(parsed_preview) = parse_preview_path(path) {
        if !config.preview_enabled {
            return write_response(
                &mut stream,
                "403 Forbidden",
                "application/json; charset=utf-8",
                b"{\"error\":\"live preview is disabled; pass --ui-preview to enable on non-loopback addresses\"}",
                head_only,
                &[("Cache-Control", "no-store")],
            )
            .map(|()| None);
        }
        let (node_name, action) = match parsed_preview {
            Ok(pair) => pair,
            Err(msg) => {
                let body = json!({ "error": msg }).to_string();
                return write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json; charset=utf-8",
                    body.as_bytes(),
                    head_only,
                    &[("Cache-Control", "no-store")],
                )
                .map(|()| None);
            }
        };
        let Some(source) = config
            .preview_sources
            .iter()
            .find(|src| src.node == node_name)
        else {
            return write_response(
                &mut stream,
                "404 Not Found",
                "application/json; charset=utf-8",
                b"{\"error\":\"preview source not found for node\"}",
                head_only,
                &[("Cache-Control", "no-store")],
            )
            .map(|()| None);
        };
        drop(reader);
        return handle_preview_request(
            stream,
            source,
            action,
            &headers,
            head_only,
            &config.active_preview_streams,
            stop,
        );
    }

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
            let body = snapshot_to_json_with_config(&snap, graph, config).to_string();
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
    .map(|()| None)
}

pub(crate) fn write_response(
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
        "control_enabled": false,
        "control_auth_required": false,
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

fn snapshot_to_json_with_config(
    snap: &GraphDiagnosticsSnapshot,
    graph: &Graph,
    config: &ServerConfig,
) -> Value {
    let mut val = snapshot_to_json(snap, &config.graph_path);
    if let Some(root) = val.as_object_mut() {
        root.insert("read_only".into(), json!(!config.control_enabled));
        root.insert("control_enabled".into(), json!(config.control_enabled));
        root.insert(
            "control_auth_required".into(),
            json!(config.control_token.is_some()),
        );
        let preview_sources_json: Vec<Value> = if config.preview_enabled {
            config
                .preview_sources
                .iter()
                .map(PreviewSource::descriptor_json)
                .collect()
        } else {
            Vec::new()
        };
        let mut preview_obj = Map::new();
        preview_obj.insert("enabled".into(), json!(config.preview_enabled));
        preview_obj.insert(
            "available_sources".into(),
            json!(config.preview_sources.len()),
        );
        if let Some(reason) = config.preview_disabled_reason {
            preview_obj.insert("disabled_reason".into(), json!(reason));
        }
        preview_obj.insert("sources".into(), Value::Array(preview_sources_json));
        preview_obj.insert("max_streams".into(), json!(ui_preview::MAX_PREVIEW_STREAMS));
        root.insert("preview".into(), Value::Object(preview_obj));
        if let Some(nodes) = root.get_mut("nodes").and_then(Value::as_array_mut) {
            for node_val in nodes {
                let Some(node_obj) = node_val.as_object_mut() else {
                    continue;
                };
                let Some(name) = node_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                else {
                    continue;
                };
                if let Some(ports) = graph.node_output_ports(&name) {
                    node_obj.insert("output_ports".into(), json!(ports));
                }
                if let Some(stages) = graph.block_stage_names(&name) {
                    node_obj.insert("block_stages".into(), json!(stages));
                } else if let Ok(st) = graph.node_options_status(&name) {
                    node_obj.insert("options_version".into(), json!(st.version));
                    node_obj.insert("options_pending".into(), json!(st.pending_updates));
                    node_obj.insert("options_applied".into(), json!(st.applied_updates));
                    node_obj.insert("options_rejected".into(), json!(st.rejected_updates));
                    node_obj.insert(
                        "last_options_rejected_version".into(),
                        json!(st.last_rejected_version),
                    );
                    node_obj.insert("last_options_error".into(), json!(st.last_rejection_error));
                }
            }
        }
    }
    val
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
    use lmflow::{register_kernel, Kernel, KernelCtx, MetadataValue, Packet};
    use std::sync::Once;

    #[derive(Default)]
    struct UiControlThresholdKernel {
        threshold: f64,
    }

    impl Kernel for UiControlThresholdKernel {
        fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
            self.threshold = cc.option_f64("threshold", 0.5);
            Ok(())
        }

        fn on_options_updated(&mut self, cc: &mut KernelCtx) -> Result<()> {
            let next = cc.option_f64("threshold", self.threshold);
            if !(0.0..=1.0).contains(&next) {
                return Err(cc.fail(&format!("threshold {next} out of valid range [0.0, 1.0]")));
            }
            self.threshold = next;
            Ok(())
        }

        fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
            let score = cc.input(0).and_then(Packet::as_f64).unwrap_or(0.0);
            let mut pkt = Packet::from_string(&format!(
                "pass={};th={:.2};ver={}",
                if score >= self.threshold { 1 } else { 0 },
                self.threshold,
                cc.options_version()
            ));
            pkt.set_metadata("score", MetadataValue::F64(score));
            cc.emit(0, pkt)?;
            Ok(())
        }
    }

    fn register_ui_test_kernels() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            let _ = register_kernel::<UiControlThresholdKernel>("UiControlThresholdKernel");
        });
    }

    fn raw_http(
        addr: SocketAddr,
        method: &str,
        path: &str,
        extra_headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).expect("connect to test UiServer");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        let body_bytes = body.unwrap_or("").as_bytes();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
        for (k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if body.is_some() {
            req.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body_bytes.len()
            ));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).expect("write request");
        if !body_bytes.is_empty() {
            stream.write_all(body_bytes).expect("write body");
        }
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).expect("read response");
        let text = String::from_utf8(buf).expect("UTF-8 HTTP response");
        let (headers, resp_body) = text.split_once("\r\n\r\n").expect("HTTP separator");
        let status: u16 = headers
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, headers.to_string(), resp_body.to_string())
    }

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
        assert!(INDEX_HTML.contains("/api/nodes/"));
        assert!(INDEX_HTML.contains("preview-strip"));
    }

    #[test]
    fn parse_node_options_path_handles_encoded_block_stages_and_rejects_malformed() {
        assert_eq!(
            parse_node_options_path("/api/nodes/router/options"),
            Some(Ok("router".into()))
        );
        assert_eq!(
            parse_node_options_path("/api/nodes/pipe%2Fgate/options"),
            Some(Ok("pipe/gate".into()))
        );
        assert_eq!(
            parse_node_options_path("/api/nodes/pipe/gate/options"),
            Some(Ok("pipe/gate".into()))
        );
        assert!(matches!(
            parse_node_options_path("/api/nodes/%ZZ/options"),
            Some(Err(_))
        ));
        assert!(matches!(
            parse_node_options_path("/api/nodes//options"),
            Some(Err(_))
        ));
        assert_eq!(parse_node_options_path("/api/snapshot"), None);
    }

    #[test]
    fn origin_guard_blocks_cross_origin_and_dns_rebinding_on_loopback() {
        let local: SocketAddr = "127.0.0.1:8080".parse().unwrap();
        let no_origin = BTreeMap::new();
        assert!(is_origin_allowed(&no_origin, local));

        for ok in [
            "http://127.0.0.1:8080",
            "http://localhost:8080",
            "http://[::1]:8080",
        ] {
            let mut h = BTreeMap::new();
            h.insert("origin".into(), ok.into());
            assert!(is_origin_allowed(&h, local), "should allow {ok}");
        }

        for bad in [
            "http://evil.example:8080",
            "https://127.0.0.1:8080",
            "http://127.0.0.1:9999",
            "null",
            "http://127.0.0.1:8080/extra",
        ] {
            let mut h = BTreeMap::new();
            h.insert("origin".into(), bad.into());
            h.insert("host".into(), "evil.example:8080".into());
            assert!(!is_origin_allowed(&h, local), "should reject {bad}");
        }
    }

    #[test]
    fn non_loopback_control_requires_bearer_token() {
        register_ui_test_kernels();
        let graph = Arc::new(
            Graph::from_yaml(
                r#"
nodes:
  - name: gate
    kernel: UiControlThresholdKernel
    input_ports: [in]
    output_ports: [out]
input_ports: [in]
output_ports: [out]
"#,
            )
            .unwrap(),
        );

        let err = UiServer::start_with_options(
            Arc::clone(&graph),
            "test.yaml",
            "0.0.0.0:0",
            UiServerOptions {
                control_enabled: true,
                control_token: None,
                ..Default::default()
            },
        )
        .err()
        .expect("non-loopback --ui-control without token must fail");
        assert!(matches!(err, Error::InvalidArg(_)));

        let srv = UiServer::start_with_options(
            Arc::clone(&graph),
            "test.yaml",
            "0.0.0.0:0",
            UiServerOptions {
                control_enabled: true,
                control_token: Some("top-secret-token".into()),
                ..Default::default()
            },
        )
        .expect("non-loopback --ui-control with token should start");
        assert!(srv.control_enabled());
        assert!(srv.control_auth_required());
    }

    #[test]
    fn live_control_updates_rollback_diagnostics_block_stages_routes_and_auth() {
        register_ui_test_kernels();
        let graph = Arc::new(
            Graph::from_yaml(
                r#"
nodes:
  - name: gate
    kernel: UiControlThresholdKernel
    input_ports: [score]
    output_ports: [scored]
    options: { threshold: 0.50, tag: init }
  - name: router
    type: route
    input_ports: [scored]
    output_ports: [high, low]
    mode: first
    routes:
      - to: high
        when: { metadata: score, op: gte, value: 0.8 }
      - to: low
        default: true
  - name: pipe
    input_ports: [low]
    output_ports: [low_out]
    block:
      - name: stage
        kernel: UiControlThresholdKernel
        input_ports: [low]
        output_ports: [low_out]
        options: { threshold: 0.40 }
input_ports: [score]
output_ports: [high, low_out]
"#,
            )
            .unwrap(),
        );
        let high = graph.add_poller("high").unwrap();
        let low = graph.add_poller("low_out").unwrap();
        graph.start().unwrap();
        let input = graph.input("score").unwrap();

        // Start with bearer token to test auth guard + live updates end-to-end.
        let srv = UiServer::start_with_options(
            Arc::clone(&graph),
            "control_test.yaml",
            "127.0.0.1:0",
            UiServerOptions {
                control_enabled: true,
                control_token: Some("s3cr3t".into()),
                ..Default::default()
            },
        )
        .unwrap();
        let addr = srv.local_addr();
        let auth = [("Authorization", "Bearer s3cr3t")];

        // 1. Snapshot advertises control_enabled=true, read_only=false, block_stages, output_ports.
        let (st, _, body) = raw_http(addr, "GET", "/api/snapshot", &[], None);
        assert_eq!(st, 200);
        let snap: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(snap["read_only"], false);
        assert_eq!(snap["control_enabled"], true);
        assert_eq!(snap["control_auth_required"], true);
        let pipe_node = snap["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["name"] == "pipe")
            .unwrap();
        assert_eq!(pipe_node["block_stages"], json!(["pipe/stage"]));

        // 2. Missing/wrong bearer token rejected with 401; cross-origin rejected with 403.
        let (st, hdrs, _) = raw_http(addr, "GET", "/api/nodes/gate/options", &[], None);
        assert_eq!(st, 401);
        assert!(hdrs.contains("WWW-Authenticate: Bearer"));
        let (st, _, _) = raw_http(
            addr,
            "POST",
            "/api/nodes/gate/options",
            &[
                ("Authorization", "Bearer s3cr3t"),
                ("Origin", "http://evil.test:8080"),
            ],
            Some(r#"{"options":{"threshold":0.7}}"#),
        );
        assert_eq!(st, 403);

        // 3. GET active options for node and block stage; outer block node gives helpful 400.
        let (st, _, body) = raw_http(addr, "GET", "/api/nodes/gate/options", &auth, None);
        assert_eq!(st, 200);
        let gopt: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(gopt["version"], 0);
        assert_eq!(gopt["options"]["threshold"], 0.5);

        let (st, _, body) = raw_http(addr, "GET", "/api/nodes/pipe/options", &auth, None);
        assert_eq!(st, 400);
        let berr: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(berr["block_stages"], json!(["pipe/stage"]));

        let (st, _, body) = raw_http(addr, "GET", "/api/nodes/pipe%2Fstage/options", &auth, None);
        assert_eq!(st, 200);
        let sopt: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(sopt["options"]["threshold"], 0.4);

        // 4. Valid live merge-patch update on gate takes effect on next packet.
        let (st, _, body) = raw_http(
            addr,
            "POST",
            "/api/nodes/gate/options",
            &auth,
            Some(r#"{"options":{"threshold":0.70},"mode":"merge_patch"}"#),
        );
        assert_eq!(st, 200);
        let res: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["target_version"], 1);
        input.send(Packet::from_f64(0.60).at(Timestamp(1))).unwrap();
        let out1 = low.next().unwrap();
        assert!(out1.as_str().unwrap().contains("pass=0;th=0.40"));
        let (st, _, body) = raw_http(addr, "GET", "/api/nodes/gate/options", &auth, None);
        assert_eq!(st, 200);
        let gopt: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(gopt["version"], 1);
        assert_eq!(gopt["options"]["threshold"], 0.7);
        assert_eq!(gopt["options"]["tag"], "init");
        assert_eq!(gopt["applied_updates"], 1);
        assert_eq!(gopt["rejected_updates"], 0);

        // 5. Invalid kernel update (-0.5) triggers async rollback and reports diagnostic via API!
        let (st, _, body) = raw_http(
            addr,
            "POST",
            "/api/nodes/gate/options",
            &auth,
            Some(r#"{"options":{"threshold":-0.5}}"#),
        );
        assert_eq!(st, 200);
        let queued: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(queued["target_version"], 2);
        input.send(Packet::from_f64(0.60).at(Timestamp(2))).unwrap();
        let _ = low.next().unwrap();
        let (st, _, body) = raw_http(addr, "GET", "/api/nodes/gate/options", &auth, None);
        assert_eq!(st, 200);
        let gopt: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            gopt["version"], 1,
            "active version must stay rolled back at v1"
        );
        assert_eq!(gopt["rejected_updates"], 1);
        assert_eq!(gopt["last_rejected_version"], 2);
        assert!(gopt["last_rejection_error"]
            .as_str()
            .unwrap()
            .contains("out of valid range"));

        // 6. Live route rule switch + invalid route sync rejection!
        let (st, _, body) = raw_http(
            addr,
            "POST",
            "/api/nodes/router/options",
            &auth,
            Some(r#"{"options":{"routes":[{"to":"no_such_port","default":true}]}}"#),
        );
        assert_eq!(st, 400);
        let rerr: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(rerr["ok"], false);
        assert!(rerr["error"]
            .as_str()
            .unwrap()
            .contains("unknown output port"));

        let (st, _, body) = raw_http(
            addr,
            "POST",
            "/api/nodes/router/options",
            &auth,
            Some(
                r#"{"options":{"routes":[{"to":"high","when":{"metadata":"score","op":"gte","value":0.5}},{"to":"low","default":true}]}}"#,
            ),
        );
        assert_eq!(st, 200);
        let rres: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(rres["ok"], true);
        input.send(Packet::from_f64(0.60).at(Timestamp(3))).unwrap();
        let hi_pkt = high.next().expect("score 0.60 should now route to high");
        assert!(hi_pkt.as_str().unwrap().contains("th=0.70;ver=1"));

        // 7. Scheduled effective_ts update on block stage pipe/stage.
        let (st, _, body) = raw_http(
            addr,
            "POST",
            "/api/nodes/pipe%2Fstage/options",
            &auth,
            Some(r#"{"options":{"threshold":0.9},"mode":"replace","effective_ts":10}"#),
        );
        assert_eq!(st, 200);
        let sres: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(sres["status"], "scheduled");

        // 8. POST to non-control path returns 405; PUT/DELETE return 405.
        let (st, _, _) = raw_http(addr, "POST", "/api/snapshot", &auth, Some("{}"));
        assert_eq!(st, 405);
        let (st, _, _) = raw_http(addr, "DELETE", "/api/nodes/gate/options", &auth, None);
        assert_eq!(st, 405);

        graph.close_all_inputs();
        graph.wait_done().unwrap();
        let _ = graph.shutdown();
    }

    fn raw_http_bytes(
        addr: SocketAddr,
        method: &str,
        path: &str,
        extra_headers: &[(&str, &str)],
    ) -> (u16, String, Vec<u8>) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
        for (k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        s.write_all(req.as_bytes()).unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        let sep = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP separator");
        let hdrs = String::from_utf8(buf[..sep].to_vec()).unwrap();
        let code: u16 = hdrs
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (code, hdrs, buf[sep + 4..].to_vec())
    }

    fn make_minimal_wav(pcm_bytes: &[u8]) -> Vec<u8> {
        let sample_rate: u32 = 16_000;
        let channels: u16 = 1;
        let bits_per_sample: u16 = 16;
        let byte_rate: u32 = sample_rate * u32::from(channels) * u32::from(bits_per_sample / 8);
        let block_align: u16 = channels * (bits_per_sample / 8);
        let data_len = pcm_bytes.len() as u32;
        let riff_len = 36 + data_len;
        let mut out = Vec::with_capacity(44 + pcm_bytes.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_len.to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits_per_sample.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(pcm_bytes);
        out
    }

    #[test]
    fn preview_endpoints_serve_all_modalities_and_enforce_security_defaults() {
        use crate::ui_preview::{PreviewSource, PreviewTarget};
        use std::sync::Mutex;

        register_ui_test_kernels();
        let graph = Arc::new(
            Graph::from_yaml(
                r#"
nodes:
  - name: gate
    kernel: UiControlThresholdKernel
    input_ports: [in]
    output_ports: [out]
input_ports: [in]
output_ports: [out]
"#,
            )
            .unwrap(),
        );

        let dir =
            std::env::temp_dir().join(format!("lmflow_ui_preview_http_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let png_path = dir.join("frame.png");
        let png_bytes = b"\x89PNG\r\n\x1a\nMOCKPNGDATA";
        std::fs::write(&png_path, png_bytes).unwrap();

        let text_path = dir.join("tokens.jsonl");
        std::fs::write(
            &text_path,
            "{\"text\":\"Merry \",\"is_final\":false}\n{\"text\":\"Christmas!\",\"is_final\":true}\n",
        )
        .unwrap();

        let wav_path = dir.join("reply.wav");
        let wav_bytes = make_minimal_wav(&vec![0x11u8; 3200]); // 0.1s at 16kHz 16-bit mono
        std::fs::write(&wav_path, &wav_bytes).unwrap();

        // Spawn a tiny mock loopback MJPEG server handling /snapshot.jpg and /stream.mjpg.
        let mock_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mock_port = mock_listener.local_addr().unwrap().port();
        let mock_stop = Arc::new(AtomicBool::new(false));
        let mock_stop_t = Arc::clone(&mock_stop);
        mock_listener.set_nonblocking(true).unwrap();
        let mock_jpeg = b"\xff\xd8\xff\xe0MOCKJPEG\xff\xd9".to_vec();
        let mock_jpeg_t = mock_jpeg.clone();
        let mock_thread = thread::spawn(move || {
            while !mock_stop_t.load(Ordering::Relaxed) {
                match mock_listener.accept() {
                    Ok((mut conn, _)) => {
                        let _ = conn.set_nonblocking(false);
                        let _ = conn.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut line = String::new();
                        let mut rdr = BufReader::new(conn.try_clone().unwrap());
                        let _ = rdr.read_line(&mut line);
                        if line.contains("/snapshot.jpg") {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                mock_jpeg_t.len()
                            );
                            let _ = conn.write_all(hdr.as_bytes());
                            let _ = conn.write_all(&mock_jpeg_t);
                        } else if line.contains("/stream.mjpg") {
                            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=lmflowmjpeg\r\nConnection: close\r\n\r\n";
                            let _ = conn.write_all(hdr.as_bytes());
                            for _ in 0..2 {
                                let part = format!(
                                    "--lmflowmjpeg\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
                                    mock_jpeg_t.len()
                                );
                                let _ = conn.write_all(part.as_bytes());
                                let _ = conn.write_all(&mock_jpeg_t);
                                let _ = conn.write_all(b"\r\n");
                            }
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        let make_sources = || {
            vec![
                PreviewSource {
                    node: "cam".into(),
                    kernel: "MjpegHttpSink".into(),
                    title: "Live Cam".into(),
                    role: "output",
                    target: PreviewTarget::VideoMjpeg {
                        host: std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
                        port: Some(mock_port),
                        port_file: None,
                        snapshot_path: None,
                        last_frame: Arc::new(Mutex::new(None)),
                    },
                },
                PreviewSource {
                    node: "img".into(),
                    kernel: "ImageWrite".into(),
                    title: "img".into(),
                    role: "output",
                    target: PreviewTarget::ImageFile {
                        path: png_path.clone(),
                        content_type: "image/png",
                    },
                },
                PreviewSource {
                    node: "txt".into(),
                    kernel: "TextStreamSink".into(),
                    title: "txt".into(),
                    role: "output",
                    target: PreviewTarget::TextStream {
                        path: text_path.clone(),
                        format: "jsonl".into(),
                    },
                },
                PreviewSource {
                    node: "wav".into(),
                    kernel: "WavAudioSink".into(),
                    title: "wav".into(),
                    role: "output",
                    target: PreviewTarget::AudioWav {
                        path: wav_path.clone(),
                    },
                },
            ]
        };

        // 1. Loopback default: preview enabled automatically.
        let srv = UiServer::start_with_options(
            Arc::clone(&graph),
            "preview_test.yaml",
            "127.0.0.1:0",
            UiServerOptions {
                control_enabled: true,
                control_token: None,
                preview_enabled: None,
                preview_sources: make_sources(),
            },
        )
        .unwrap();
        assert!(srv.preview_enabled());
        let addr = srv.local_addr();

        // Snapshot advertises preview descriptors with zero raw filesystem path leakage.
        let (st, _, body) = raw_http(addr, "GET", "/api/snapshot", &[], None);
        assert_eq!(st, 200);
        let snap: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(snap["preview"]["enabled"], true);
        assert_eq!(snap["preview"]["sources"].as_array().unwrap().len(), 4);
        assert!(!body.contains("tokens.jsonl"));
        assert!(!body.contains("reply.wav"));

        // Image frame GET + HEAD
        let (st, hdrs, bytes) = raw_http_bytes(addr, "GET", "/api/preview/img/frame", &[]);
        assert_eq!(st, 200);
        assert!(hdrs.contains("Content-Type: image/png"));
        assert!(hdrs.contains("X-LMFlow-Mtime-Ms:"));
        assert_eq!(bytes, png_bytes);
        let (st, _, head_bytes) = raw_http_bytes(addr, "HEAD", "/api/preview/img/frame", &[]);
        assert_eq!(st, 200);
        assert!(head_bytes.is_empty());

        // Text stream JSONL assembly
        let (st, _, txt_body) = raw_http(addr, "GET", "/api/preview/txt/text", &[], None);
        assert_eq!(st, 200);
        let txt_json: Value = serde_json::from_str(&txt_body).unwrap();
        assert_eq!(txt_json["text"], "Merry Christmas!");
        assert_eq!(txt_json["token_count"], 2);
        assert_eq!(txt_json["is_final"], true);

        // WAV full GET + Range 206 + invalid Range 416
        let (st, hdrs, wav_body) = raw_http_bytes(addr, "GET", "/api/preview/wav/audio", &[]);
        assert_eq!(st, 200);
        assert!(hdrs.contains("Content-Type: audio/wav"));
        assert!(hdrs.contains("Accept-Ranges: bytes"));
        assert!(hdrs.contains("X-LMFlow-Duration-Ms: 100"));
        assert_eq!(wav_body, wav_bytes);

        let (st, hdrs, part) = raw_http_bytes(
            addr,
            "GET",
            "/api/preview/wav/audio",
            &[("Range", "bytes=0-43")],
        );
        assert_eq!(st, 206);
        assert!(hdrs.contains(&format!("Content-Range: bytes 0-43/{}", wav_bytes.len())));
        assert_eq!(part, &wav_bytes[..44]);

        let (st, _, _) = raw_http_bytes(
            addr,
            "GET",
            "/api/preview/wav/audio",
            &[("Range", "bytes=999999-")],
        );
        assert_eq!(st, 416);

        // MJPEG live snapshot + bounded stream relay
        let (st, hdrs, jpeg) = raw_http_bytes(addr, "GET", "/api/preview/cam/frame", &[]);
        assert_eq!(st, 200);
        assert!(hdrs.contains("Content-Type: image/jpeg"));
        assert_eq!(jpeg, mock_jpeg);

        let (st, hdrs, mjpeg_body) = raw_http_bytes(addr, "GET", "/api/preview/cam/stream", &[]);
        assert_eq!(st, 200);
        assert!(hdrs.contains("multipart/x-mixed-replace; boundary=lmflowmjpeg"));
        assert!(
            mjpeg_body
                .windows(mock_jpeg.len())
                .filter(|w| *w == mock_jpeg.as_slice())
                .count()
                == 2
        );

        // Strictly read-only: POST to preview endpoints must return 405 even when --ui-control is enabled.
        let (st, hdrs, _) = raw_http(addr, "POST", "/api/preview/txt/text", &[], Some("{}"));
        assert_eq!(st, 405);
        assert!(hdrs.contains("Allow: GET, HEAD"));

        // Capture final frame, shut down mock MJPEG upstream, and verify cached frame stays available (--ui-keep-open).
        srv.capture_final_preview_frames();
        mock_stop.store(true, Ordering::SeqCst);
        mock_thread.join().unwrap();
        let (st, _, cached_jpeg) = raw_http_bytes(addr, "GET", "/api/preview/cam/frame", &[]);
        assert_eq!(st, 200);
        assert_eq!(cached_jpeg, mock_jpeg);
        drop(srv);

        // 2. Non-loopback default: preview MUST be disabled unless --ui-preview is explicit.
        let non_loop = UiServer::start_with_options(
            Arc::clone(&graph),
            "preview_test.yaml",
            "0.0.0.0:0",
            UiServerOptions {
                control_enabled: false,
                control_token: None,
                preview_enabled: None,
                preview_sources: make_sources(),
            },
        )
        .unwrap();
        assert!(!non_loop.preview_enabled());
        let nl_addr = SocketAddr::new(
            std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            non_loop.local_addr().port(),
        );
        let (st, _, body) = raw_http(nl_addr, "GET", "/api/snapshot", &[], None);
        assert_eq!(st, 200);
        let nl_snap: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(nl_snap["preview"]["enabled"], false);
        assert_eq!(nl_snap["preview"]["disabled_reason"], "non_loopback");
        assert_eq!(nl_snap["preview"]["available_sources"], 4);
        assert!(nl_snap["preview"]["sources"].as_array().unwrap().is_empty());
        let (st, _, _) = raw_http(nl_addr, "GET", "/api/preview/img/frame", &[], None);
        assert_eq!(st, 403);
        drop(non_loop);

        // 3. Explicit --no-ui-preview disables preview even on loopback.
        let disabled = UiServer::start_with_options(
            Arc::clone(&graph),
            "preview_test.yaml",
            "127.0.0.1:0",
            UiServerOptions {
                preview_enabled: Some(false),
                preview_sources: make_sources(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!disabled.preview_enabled());
        let (st, _, _) = raw_http(
            disabled.local_addr(),
            "GET",
            "/api/preview/img/frame",
            &[],
            None,
        );
        assert_eq!(st, 403);
        drop(disabled);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
