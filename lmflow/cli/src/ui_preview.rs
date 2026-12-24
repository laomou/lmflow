//! Read-only live preview discovery and HTTP handlers for `lmflow run --ui`.
//!
//! Auto-discovers supported media/text nodes directly from the parsed `GraphConfig`
//! so that `lmflow run <graph.yaml> --ui` can surface live MJPEG video streams,
//! local image frames, streaming LLM/ASR text outputs, and WAV audio playback
//! without exposing arbitrary URLs or filesystem paths.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, UNIX_EPOCH};

use lmflow::config::{GraphConfig, NodeConfig};
use lmflow::Graph;
use serde_json::{json, Value};

use crate::ui::{percent_decode, write_response};

pub const MAX_PREVIEW_STREAMS: usize = 8;
const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_AUDIO_BYTES: usize = 64 * 1024 * 1024;
const MAX_TEXT_TAIL_BYTES: usize = 64 * 1024;
const MAX_MJPEG_FRAME_BYTES: usize = 8 * 1024 * 1024;
const MAX_UPSTREAM_HEADER_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewKind {
    VideoMjpeg,
    ImageFile,
    TextStream,
    AudioWav,
}

impl PreviewKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VideoMjpeg => "video_mjpeg",
            Self::ImageFile => "image_file",
            Self::TextStream => "text_stream",
            Self::AudioWav => "audio_wav",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewAction {
    Stream,
    Frame,
    Text,
    Audio,
}

#[derive(Debug, Clone)]
pub enum PreviewTarget {
    VideoMjpeg {
        host: IpAddr,
        port: Option<u16>,
        port_file: Option<PathBuf>,
        snapshot_path: Option<PathBuf>,
        last_frame: Arc<Mutex<Option<Vec<u8>>>>,
    },
    ImageFile {
        path: PathBuf,
        content_type: &'static str,
    },
    TextStream {
        path: PathBuf,
        format: String,
    },
    AudioWav {
        path: PathBuf,
    },
}

#[derive(Debug, Clone)]
pub struct PreviewSource {
    pub node: String,
    pub kernel: String,
    pub title: String,
    pub role: &'static str,
    pub target: PreviewTarget,
}

impl PreviewSource {
    pub fn kind(&self) -> PreviewKind {
        match &self.target {
            PreviewTarget::VideoMjpeg { .. } => PreviewKind::VideoMjpeg,
            PreviewTarget::ImageFile { .. } => PreviewKind::ImageFile,
            PreviewTarget::TextStream { .. } => PreviewKind::TextStream,
            PreviewTarget::AudioWav { .. } => PreviewKind::AudioWav,
        }
    }

    pub fn descriptor_json(&self) -> Value {
        let enc = percent_encode_path_segment(&self.node);
        let mut obj = json!({
            "node": self.node,
            "kernel": self.kernel,
            "kind": self.kind().as_str(),
            "title": self.title,
            "role": self.role,
        });
        if let Some(map) = obj.as_object_mut() {
            match &self.target {
                PreviewTarget::VideoMjpeg { .. } => {
                    map.insert(
                        "stream_url".into(),
                        json!(format!("/api/preview/{enc}/stream")),
                    );
                    map.insert(
                        "frame_url".into(),
                        json!(format!("/api/preview/{enc}/frame")),
                    );
                }
                PreviewTarget::ImageFile { .. } => {
                    map.insert(
                        "frame_url".into(),
                        json!(format!("/api/preview/{enc}/frame")),
                    );
                }
                PreviewTarget::TextStream { format, .. } => {
                    map.insert("format".into(), json!(format));
                    map.insert("text_url".into(), json!(format!("/api/preview/{enc}/text")));
                }
                PreviewTarget::AudioWav { .. } => {
                    map.insert(
                        "audio_url".into(),
                        json!(format!("/api/preview/{enc}/audio")),
                    );
                }
            }
        }
        obj
    }
}

/// Auto-discover supported read-only preview sources from a constructed `Graph`.
///
/// Covers all expanded nodes (including subgraphs, `include:` files, and substituted
/// task parameters).
pub fn discover_preview_sources_from_graph(graph: &Graph) -> Vec<PreviewSource> {
    let snap = graph.diagnostics_snapshot();
    let mut out = Vec::new();
    let mut seen_nodes = BTreeSet::new();
    for node in &snap.nodes {
        let Ok((opts_raw, _)) = graph.node_options_json(&node.name) else {
            continue;
        };
        let opts: Value = serde_json::from_str(&opts_raw).unwrap_or(Value::Null);
        let has_inputs = !node.input_queues.is_empty();
        if let Some(source) = inspect_json_node(&node.name, &node.kernel, has_inputs, &opts) {
            if seen_nodes.insert(source.node.clone()) {
                out.push(source);
            }
        }
    }
    out
}

/// Merge two preview-source lists, preserving order and deduplicating by node name.
pub fn merge_preview_sources(
    primary: Vec<PreviewSource>,
    secondary: Vec<PreviewSource>,
) -> Vec<PreviewSource> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(primary.len() + secondary.len());
    for src in primary.into_iter().chain(secondary) {
        if seen.insert(src.node.clone()) {
            out.push(src);
        }
    }
    out
}

fn inspect_json_node(
    runtime_name: &str,
    kernel: &str,
    has_inputs: bool,
    opts: &Value,
) -> Option<PreviewSource> {
    let opt_str = |key: &str| opts.get(key).and_then(Value::as_str);
    let opt_i64 = |key: &str| -> Option<i64> {
        let val = opts.get(key)?;
        if let Some(i) = val.as_i64() {
            return Some(i);
        }
        if let Some(u) = val.as_u64() {
            return i64::try_from(u).ok();
        }
        val.as_str().and_then(|s| s.trim().parse::<i64>().ok())
    };
    let opt_path = |key: &str| -> Option<PathBuf> {
        let raw = opt_str(key)?.trim();
        (!raw.is_empty()).then(|| PathBuf::from(raw))
    };

    match kernel {
        "MjpegHttpSink" => {
            let raw_bind = opt_str("bind").unwrap_or("127.0.0.1");
            let host = resolve_loopback_host(raw_bind)?;
            let raw_port = opt_i64("port").unwrap_or(8081);
            if !(0..=65535).contains(&raw_port) {
                return None;
            }
            let port = (raw_port > 0).then_some(raw_port as u16);
            let port_file = opt_path("port_file");
            if port.is_none() && port_file.is_none() {
                return None;
            }
            let snapshot_path = opt_path("snapshot_path");
            let title = opt_str("title")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(runtime_name)
                .to_string();
            Some(PreviewSource {
                node: runtime_name.to_string(),
                kernel: kernel.to_string(),
                title,
                role: "output",
                target: PreviewTarget::VideoMjpeg {
                    host,
                    port,
                    port_file,
                    snapshot_path,
                    last_frame: Arc::new(Mutex::new(None)),
                },
            })
        }
        "ImageRead" => {
            if has_inputs {
                return None;
            }
            let path = opt_path("path")?;
            let content_type = image_content_type(&path)?;
            Some(PreviewSource {
                node: runtime_name.to_string(),
                kernel: kernel.to_string(),
                title: runtime_name.to_string(),
                role: "input",
                target: PreviewTarget::ImageFile { path, content_type },
            })
        }
        "ImageWrite" => {
            let path = opt_path("path")?;
            let content_type = image_content_type(&path)?;
            Some(PreviewSource {
                node: runtime_name.to_string(),
                kernel: kernel.to_string(),
                title: runtime_name.to_string(),
                role: "output",
                target: PreviewTarget::ImageFile { path, content_type },
            })
        }
        "TextStreamSink" => {
            let path = opt_path("path").or_else(|| opt_path("output_path"))?;
            let format = opt_str("format")
                .unwrap_or("jsonl")
                .trim()
                .to_ascii_lowercase();
            Some(PreviewSource {
                node: runtime_name.to_string(),
                kernel: kernel.to_string(),
                title: runtime_name.to_string(),
                role: "output",
                target: PreviewTarget::TextStream { path, format },
            })
        }
        "TranscriptSink" => {
            let path = opt_path("output_path").or_else(|| opt_path("path"))?;
            let format = opt_str("format")
                .unwrap_or("text")
                .trim()
                .to_ascii_lowercase();
            Some(PreviewSource {
                node: runtime_name.to_string(),
                kernel: kernel.to_string(),
                title: runtime_name.to_string(),
                role: "output",
                target: PreviewTarget::TextStream { path, format },
            })
        }
        "OnnxJsonSink" => {
            let path = opt_path("output_path").or_else(|| opt_path("path"))?;
            Some(PreviewSource {
                node: runtime_name.to_string(),
                kernel: kernel.to_string(),
                title: runtime_name.to_string(),
                role: "output",
                target: PreviewTarget::TextStream {
                    path,
                    format: "jsonl".into(),
                },
            })
        }
        "WavAudioSink" => {
            let path = opt_path("output_path").or_else(|| opt_path("path"))?;
            Some(PreviewSource {
                node: runtime_name.to_string(),
                kernel: kernel.to_string(),
                title: runtime_name.to_string(),
                role: "output",
                target: PreviewTarget::AudioWav { path },
            })
        }
        "WavAudioSource" => {
            let path = opt_path("path")?;
            Some(PreviewSource {
                node: runtime_name.to_string(),
                kernel: kernel.to_string(),
                title: runtime_name.to_string(),
                role: "input",
                target: PreviewTarget::AudioWav { path },
            })
        }
        "AudioPlaybackSink" => {
            let backend = opt_str("backend").map(|s| s.trim().to_ascii_lowercase());
            if !matches!(backend.as_deref(), None | Some("wav")) {
                return None;
            }
            let path = opt_path("output_wav")?;
            Some(PreviewSource {
                node: runtime_name.to_string(),
                kernel: kernel.to_string(),
                title: runtime_name.to_string(),
                role: "output",
                target: PreviewTarget::AudioWav { path },
            })
        }
        "AudioCaptureSource" => {
            let backend = opt_str("backend").map(|s| s.trim().to_ascii_lowercase());
            if !matches!(backend.as_deref(), None | Some("wav")) {
                return None;
            }
            let path = opt_path("input_wav")?;
            Some(PreviewSource {
                node: runtime_name.to_string(),
                kernel: kernel.to_string(),
                title: runtime_name.to_string(),
                role: "input",
                target: PreviewTarget::AudioWav { path },
            })
        }
        _ => None,
    }
}

/// Auto-discover supported read-only preview sources from a parsed `GraphConfig`.
///
/// Covers top-level nodes and nested fused `block` stages; MJPEG targets are
/// strictly restricted to loopback hosts to prevent SSRF.
pub fn discover_preview_sources(config: &GraphConfig) -> Vec<PreviewSource> {
    let mut out = Vec::new();
    let mut seen_nodes = BTreeSet::new();
    for (idx, node) in config.nodes.iter().enumerate() {
        let name = if node.name.is_empty() {
            if !node.kernel.is_empty() {
                node.kernel.clone()
            } else {
                format!("node[{idx}]")
            }
        } else {
            node.name.clone()
        };
        collect_node_preview(node, &name, &mut seen_nodes, &mut out);
    }
    out
}

fn collect_node_preview(
    node: &NodeConfig,
    runtime_name: &str,
    seen_nodes: &mut BTreeSet<String>,
    out: &mut Vec<PreviewSource>,
) {
    if let Some(stages) = node.block.as_ref() {
        for (idx, stage) in stages.iter().enumerate() {
            let stage_label = if stage.name.is_empty() {
                format!("block[{idx}]")
            } else {
                stage.name.clone()
            };
            let full_name = format!("{runtime_name}/{stage_label}");
            collect_node_preview(stage, &full_name, seen_nodes, out);
        }
        return;
    }

    let opts = serde_json::to_value(&node.options).unwrap_or(Value::Null);
    if let Some(source) = inspect_json_node(
        runtime_name,
        &node.kernel,
        !node.input_ports.is_empty(),
        &opts,
    ) {
        if seen_nodes.insert(source.node.clone()) {
            out.push(source);
        }
    }
}

/// Strictly restrict MJPEG upstream connections to local loopback addresses.
pub fn resolve_loopback_host(raw: &str) -> Option<IpAddr> {
    let trimmed = raw.trim();
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if unbracketed.is_empty()
        || unbracketed.eq_ignore_ascii_case("localhost")
        || unbracketed == "0.0.0.0"
    {
        return Some(IpAddr::V4(Ipv4Addr::LOCALHOST));
    }
    if unbracketed == "::" {
        return Some(IpAddr::V6(Ipv6Addr::LOCALHOST));
    }
    let ip: IpAddr = unbracketed.parse().ok()?;
    if ip.is_loopback() {
        Some(ip)
    } else {
        None
    }
}

pub fn image_content_type(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "jpg" | "jpeg" => Some("image/jpeg"),
        "png" => Some("image/png"),
        "webp" => Some("image/webp"),
        "bmp" => Some("image/bmp"),
        "gif" => Some("image/gif"),
        _ => None,
    }
}

pub fn percent_encode_path_segment(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// Parse `/api/preview/<node>/<action>` where `<action>` is `stream`, `frame`, `text`, or `audio`.
pub fn parse_preview_path(
    path: &str,
) -> Option<std::result::Result<(String, PreviewAction), String>> {
    let rest = path.strip_prefix("/api/preview/")?;
    let (raw_node, raw_action) = rest.rsplit_once('/')?;
    let action = match raw_action {
        "stream" => PreviewAction::Stream,
        "frame" => PreviewAction::Frame,
        "text" => PreviewAction::Text,
        "audio" => PreviewAction::Audio,
        _ => return None,
    };
    if raw_node.is_empty() {
        return Some(Err(
            "node name in `/api/preview/<name>/<action>` must not be empty".into(),
        ));
    }
    match percent_decode(raw_node) {
        Ok(decoded) if decoded.trim().is_empty() => Some(Err(
            "node name in `/api/preview/<name>/<action>` must not be empty".into(),
        )),
        Ok(decoded) => Some(Ok((decoded, action))),
        Err(err) => Some(Err(err)),
    }
}

/// Snapshot final frames from any live `MjpegHttpSink` sources before graph shutdown
/// closes their HTTP ports (used by `--ui-keep-open`).
pub fn capture_final_mjpeg_frames(sources: &[PreviewSource]) {
    for src in sources {
        if let PreviewTarget::VideoMjpeg {
            host,
            port,
            port_file,
            last_frame,
            ..
        } = &src.target
        {
            if let Some(addr) = resolve_mjpeg_addr(*host, *port, port_file.as_deref()) {
                if let Some(jpeg) = fetch_mjpeg_snapshot(addr) {
                    if let Ok(mut guard) = last_frame.lock() {
                        *guard = Some(jpeg);
                    }
                }
            }
        }
    }
}

fn resolve_mjpeg_addr(
    host: IpAddr,
    port: Option<u16>,
    port_file: Option<&Path>,
) -> Option<SocketAddr> {
    if let Some(p) = port {
        return Some(SocketAddr::new(host, p));
    }
    let path = port_file?;
    let raw = fs::read_to_string(path).ok()?;
    let parsed: u16 = raw.trim().parse().ok()?;
    (parsed > 0).then(|| SocketAddr::new(host, parsed))
}

fn fetch_mjpeg_snapshot(addr: SocketAddr) -> Option<Vec<u8>> {
    let mut upstream = TcpStream::connect_timeout(&addr, Duration::from_millis(450)).ok()?;
    let _ = upstream.set_read_timeout(Some(Duration::from_millis(900)));
    let _ = upstream.set_write_timeout(Some(Duration::from_millis(450)));
    let req = format!("GET /snapshot.jpg HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    upstream.write_all(req.as_bytes()).ok()?;

    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match upstream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len().saturating_add(n) > MAX_MJPEG_FRAME_BYTES + MAX_UPSTREAM_HEADER_BYTES {
                    return None;
                }
                raw.extend_from_slice(&chunk[..n]);
            }
            Err(_) => return None,
        }
    }
    let sep = find_header_end(&raw)?;
    let header_str = std::str::from_utf8(&raw[..sep]).ok()?;
    let status_code = parse_http_status(header_str)?;
    if status_code != 200 {
        return None;
    }
    let body = raw[sep + 4..].to_vec();
    if body.is_empty() || body.len() > MAX_MJPEG_FRAME_BYTES {
        return None;
    }
    Some(body)
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_http_status(headers: &str) -> Option<u16> {
    headers
        .lines()
        .next()?
        .split_whitespace()
        .nth(1)?
        .parse::<u16>()
        .ok()
}

fn parse_header_value(headers: &str, name: &str) -> Option<String> {
    for line in headers.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case(name) {
                return Some(v.trim().to_string());
            }
        }
    }
    None
}

struct StreamSlotGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for StreamSlotGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_stream_slot(counter: &Arc<AtomicUsize>) -> Option<StreamSlotGuard> {
    loop {
        let current = counter.load(Ordering::Acquire);
        if current >= MAX_PREVIEW_STREAMS {
            return None;
        }
        if counter
            .compare_exchange(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return Some(StreamSlotGuard {
                counter: Arc::clone(counter),
            });
        }
    }
}

/// Handle a validated `GET`/`HEAD` request to `/api/preview/<node>/<action>`.
///
/// May spawn a bounded background relay thread for `video_mjpeg` streaming responses,
/// returning its `JoinHandle` so the caller can reap finished threads and join on shutdown.
#[allow(clippy::too_many_arguments)]
pub fn handle_preview_request(
    mut stream: TcpStream,
    source: &PreviewSource,
    action: PreviewAction,
    headers: &BTreeMap<String, String>,
    head_only: bool,
    active_streams: &Arc<AtomicUsize>,
    stop: &Arc<AtomicBool>,
) -> std::io::Result<Option<JoinHandle<()>>> {
    match (&source.target, action) {
        (
            PreviewTarget::VideoMjpeg {
                host,
                port,
                port_file,
                ..
            },
            PreviewAction::Stream,
        ) => {
            let Some(addr) = resolve_mjpeg_addr(*host, *port, port_file.as_deref()) else {
                write_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "application/json; charset=utf-8",
                    b"{\"error\":\"MJPEG preview upstream port is not ready\"}",
                    head_only,
                    &[("Cache-Control", "no-store")],
                )?;
                return Ok(None);
            };
            if head_only {
                let head_resp = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: multipart/x-mixed-replace; boundary=lmflowmjpeg\r\n",
                    "Cache-Control: no-store\r\n",
                    "Connection: close\r\n",
                    "X-Content-Type-Options: nosniff\r\n\r\n"
                );
                stream.write_all(head_resp.as_bytes())?;
                stream.flush()?;
                return Ok(None);
            }
            let Some(slot) = try_acquire_stream_slot(active_streams) else {
                write_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "application/json; charset=utf-8",
                    b"{\"error\":\"too many active live preview streams\"}",
                    false,
                    &[("Cache-Control", "no-store")],
                )?;
                return Ok(None);
            };
            let stop_flag = Arc::clone(stop);
            let handle = thread::Builder::new()
                .name("lmflow-ui-mjpeg".into())
                .spawn(move || {
                    let _slot = slot;
                    relay_mjpeg_stream(stream, addr, stop_flag);
                })
                .ok();
            Ok(handle)
        }
        (
            PreviewTarget::VideoMjpeg {
                host,
                port,
                port_file,
                snapshot_path,
                last_frame,
            },
            PreviewAction::Frame,
        ) => {
            let live_jpeg = resolve_mjpeg_addr(*host, *port, port_file.as_deref())
                .and_then(fetch_mjpeg_snapshot);
            let jpeg = if let Some(bytes) = live_jpeg {
                if let Ok(mut guard) = last_frame.lock() {
                    *guard = Some(bytes.clone());
                }
                Some(bytes)
            } else if let Ok(guard) = last_frame.lock() {
                guard.clone().or_else(|| {
                    snapshot_path
                        .as_deref()
                        .and_then(|p| read_bounded_file(p, MAX_MJPEG_FRAME_BYTES).ok())
                })
            } else {
                None
            };
            match jpeg {
                Some(bytes) => {
                    write_response(
                        &mut stream,
                        "200 OK",
                        "image/jpeg",
                        &bytes,
                        head_only,
                        &[("Cache-Control", "no-store")],
                    )?;
                }
                None => {
                    write_empty_status(
                        &mut stream,
                        "204 No Content",
                        &[("Cache-Control", "no-store")],
                    )?;
                }
            }
            Ok(None)
        }
        (PreviewTarget::ImageFile { path, content_type }, PreviewAction::Frame) => {
            match fs::metadata(path) {
                Ok(meta) if meta.is_file() => {
                    let len = meta.len() as usize;
                    if len == 0 {
                        write_empty_status(
                            &mut stream,
                            "204 No Content",
                            &[("Cache-Control", "no-store")],
                        )?;
                        return Ok(None);
                    }
                    if len > MAX_IMAGE_BYTES {
                        write_response(
                            &mut stream,
                            "413 Payload Too Large",
                            "application/json; charset=utf-8",
                            b"{\"error\":\"preview image exceeds 16 MiB limit\"}",
                            head_only,
                            &[("Cache-Control", "no-store")],
                        )?;
                        return Ok(None);
                    }
                    let mtime_ms = metadata_mtime_ms(&meta).to_string();
                    let body = if head_only {
                        Vec::new()
                    } else {
                        match read_bounded_file(path, MAX_IMAGE_BYTES) {
                            Ok(bytes) => bytes,
                            Err(_) => {
                                write_empty_status(
                                    &mut stream,
                                    "204 No Content",
                                    &[("Cache-Control", "no-store")],
                                )?;
                                return Ok(None);
                            }
                        }
                    };
                    let header_len = if head_only { len } else { body.len() };
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {header_len}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\nX-LMFlow-Mtime-Ms: {mtime_ms}\r\n\r\n"
                    );
                    stream.write_all(header.as_bytes())?;
                    if !head_only {
                        stream.write_all(&body)?;
                    }
                    stream.flush()?;
                }
                _ => {
                    write_empty_status(
                        &mut stream,
                        "204 No Content",
                        &[("Cache-Control", "no-store")],
                    )?;
                }
            }
            Ok(None)
        }
        (PreviewTarget::TextStream { path, format }, PreviewAction::Text) => {
            let payload = read_text_preview(path, &source.node, &source.kernel, format).to_string();
            write_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                payload.as_bytes(),
                head_only,
                &[("Cache-Control", "no-store")],
            )?;
            Ok(None)
        }
        (PreviewTarget::AudioWav { path }, PreviewAction::Audio) => {
            handle_audio_wav(&mut stream, path, headers, head_only)?;
            Ok(None)
        }
        _ => {
            write_response(
                &mut stream,
                "404 Not Found",
                "application/json; charset=utf-8",
                b"{\"error\":\"preview action not supported for this node\"}",
                head_only,
                &[("Cache-Control", "no-store")],
            )?;
            Ok(None)
        }
    }
}

fn relay_mjpeg_stream(mut client: TcpStream, addr: SocketAddr, stop: Arc<AtomicBool>) {
    let _ = client.set_write_timeout(Some(Duration::from_secs(2)));
    let Ok(mut upstream) = TcpStream::connect_timeout(&addr, Duration::from_millis(600)) else {
        let _ = write_response(
            &mut client,
            "503 Service Unavailable",
            "application/json; charset=utf-8",
            b"{\"error\":\"MJPEG preview upstream offline\"}",
            false,
            &[("Cache-Control", "no-store")],
        );
        return;
    };
    let _ = upstream.set_read_timeout(Some(Duration::from_millis(200)));
    let _ = upstream.set_write_timeout(Some(Duration::from_millis(500)));

    let req = format!("GET /stream.mjpg HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    if upstream.write_all(req.as_bytes()).is_err() {
        return;
    }

    // Read upstream HTTP status line and response headers.
    let mut header_buf = Vec::with_capacity(512);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        match upstream.read(&mut tmp) {
            Ok(0) => return,
            Ok(n) => {
                header_buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = find_header_end(&header_buf) {
                    break pos;
                }
                if header_buf.len() > MAX_UPSTREAM_HEADER_BYTES {
                    return;
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(_) => return,
        }
    };

    let Ok(header_str) = std::str::from_utf8(&header_buf[..header_end]) else {
        return;
    };
    if parse_http_status(header_str) != Some(200) {
        let _ = write_response(
            &mut client,
            "502 Bad Gateway",
            "application/json; charset=utf-8",
            b"{\"error\":\"MJPEG upstream returned non-200 status\"}",
            false,
            &[("Cache-Control", "no-store")],
        );
        return;
    }

    let content_type = parse_header_value(header_str, "content-type")
        .unwrap_or_else(|| "multipart/x-mixed-replace; boundary=lmflowmjpeg".to_string());
    let resp_head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nCache-Control: no-store\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n"
    );
    if client.write_all(resp_head.as_bytes()).is_err() {
        return;
    }
    let initial_body = &header_buf[header_end + 4..];
    if !initial_body.is_empty() && client.write_all(initial_body).is_err() {
        return;
    }

    let mut relay_buf = [0u8; 16 * 1024];
    while !stop.load(Ordering::Relaxed) {
        match upstream.read(&mut relay_buf) {
            Ok(0) => break,
            Ok(n) => {
                if client.write_all(&relay_buf[..n]).is_err() {
                    break;
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(_) => break,
        }
    }
}

fn read_bounded_file(path: &Path, max_bytes: usize) -> std::io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let mut buf = Vec::new();
    let mut limited = file.take((max_bytes + 1) as u64);
    limited.read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "file exceeds preview size limit",
        ));
    }
    Ok(buf)
}

fn metadata_mtime_ms(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn write_empty_status(
    stream: &mut TcpStream,
    status: &str,
    extra_headers: &[(&str, &str)],
) -> std::io::Result<()> {
    let mut header =
        format!("HTTP/1.1 {status}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n");
    for (k, v) in extra_headers {
        header.push_str(k);
        header.push_str(": ");
        header.push_str(v);
        header.push_str("\r\n");
    }
    header.push_str("\r\n");
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

pub fn read_text_preview(path: &Path, node: &str, kernel: &str, format: &str) -> Value {
    let Ok(meta) = fs::metadata(path) else {
        return json!({
            "node": node,
            "kernel": kernel,
            "format": format,
            "exists": false,
            "truncated": false,
            "byte_len": 0,
            "mtime_ms": 0,
            "line_count": 0,
            "token_count": 0,
            "is_final": false,
            "text": "",
            "raw_tail": "",
        });
    };
    if !meta.is_file() {
        return json!({
            "node": node,
            "kernel": kernel,
            "format": format,
            "exists": false,
            "truncated": false,
            "byte_len": 0,
            "mtime_ms": 0,
            "line_count": 0,
            "token_count": 0,
            "is_final": false,
            "text": "",
            "raw_tail": "",
        });
    }

    let byte_len = meta.len();
    let mtime_ms = metadata_mtime_ms(&meta);
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(_) => {
            return json!({
                "node": node,
                "kernel": kernel,
                "format": format,
                "exists": false,
                "truncated": false,
                "byte_len": 0,
                "mtime_ms": 0,
                "line_count": 0,
                "token_count": 0,
                "is_final": false,
                "text": "",
                "raw_tail": "",
            });
        }
    };

    let truncated = byte_len > MAX_TEXT_TAIL_BYTES as u64;
    if truncated {
        let _ = file.seek(SeekFrom::End(-(MAX_TEXT_TAIL_BYTES as i64)));
    }
    let mut raw_bytes = Vec::new();
    let _ = file
        .take(MAX_TEXT_TAIL_BYTES as u64)
        .read_to_end(&mut raw_bytes);
    if truncated {
        if let Some(nl) = raw_bytes.iter().position(|&b| b == b'\n') {
            raw_bytes.drain(..=nl);
        }
    }

    let raw_tail = String::from_utf8_lossy(&raw_bytes).into_owned();
    let lines: Vec<&str> = raw_tail
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.is_empty())
        .collect();

    let mut assembled = String::new();
    let mut token_count = 0u64;
    let mut json_text_records = 0usize;
    let mut is_final = false;
    let mut turn_ended = false;

    for line in &lines {
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(line) {
            let has_text = obj.get("text").and_then(Value::as_str);
            let final_flag = obj
                .get("is_final")
                .and_then(Value::as_bool)
                .or_else(|| obj.get("eos").and_then(Value::as_bool))
                .unwrap_or(false);
            if let Some(chunk) = has_text {
                json_text_records += 1;
                if !chunk.is_empty() {
                    if turn_ended && !assembled.is_empty() {
                        assembled.push('\n');
                        turn_ended = false;
                    }
                    assembled.push_str(chunk);
                    token_count += 1;
                }
                if final_flag {
                    is_final = true;
                    turn_ended = true;
                } else if !chunk.is_empty() {
                    is_final = false;
                }
            }
        }
    }

    let text = if json_text_records > 0 {
        assembled.trim().to_string()
    } else {
        lines.join("\n")
    };

    json!({
        "node": node,
        "kernel": kernel,
        "format": format,
        "exists": true,
        "truncated": truncated,
        "byte_len": byte_len,
        "mtime_ms": mtime_ms,
        "line_count": lines.len(),
        "token_count": token_count,
        "is_final": is_final,
        "text": text,
        "raw_tail": raw_tail,
    })
}

fn handle_audio_wav(
    stream: &mut TcpStream,
    path: &Path,
    headers: &BTreeMap<String, String>,
    head_only: bool,
) -> std::io::Result<()> {
    let Ok(meta) = fs::metadata(path) else {
        return write_empty_status(stream, "204 No Content", &[("Cache-Control", "no-store")]);
    };
    if !meta.is_file() {
        return write_empty_status(stream, "204 No Content", &[("Cache-Control", "no-store")]);
    }
    let total_len = meta.len();
    if total_len <= 44 {
        return write_empty_status(stream, "204 No Content", &[("Cache-Control", "no-store")]);
    }
    if total_len > MAX_AUDIO_BYTES as u64 {
        return write_response(
            stream,
            "413 Payload Too Large",
            "application/json; charset=utf-8",
            b"{\"error\":\"preview WAV exceeds 64 MiB limit\"}",
            head_only,
            &[("Cache-Control", "no-store")],
        );
    }

    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(_) => {
            return write_empty_status(stream, "204 No Content", &[("Cache-Control", "no-store")]);
        }
    };
    let mut wav_hdr = [0u8; 44];
    if file.read_exact(&mut wav_hdr).is_err()
        || &wav_hdr[0..4] != b"RIFF"
        || &wav_hdr[8..12] != b"WAVE"
    {
        return write_empty_status(stream, "204 No Content", &[("Cache-Control", "no-store")]);
    }

    let byte_rate = u32::from_le_bytes([wav_hdr[28], wav_hdr[29], wav_hdr[30], wav_hdr[31]]) as u64;
    let duration_ms = total_len
        .saturating_sub(44)
        .saturating_mul(1000)
        .checked_div(byte_rate)
        .unwrap_or(0);
    let mtime_ms = metadata_mtime_ms(&meta);

    if let Some(range_val) = headers.get("range") {
        match parse_single_byte_range(range_val, total_len) {
            Some((start, end)) => {
                let slice_len = (end - start + 1) as usize;
                let mut body = Vec::new();
                if !head_only {
                    file.seek(SeekFrom::Start(start))?;
                    body.resize(slice_len, 0);
                    file.read_exact(&mut body)?;
                }
                let resp = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Type: audio/wav\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{total_len}\r\nContent-Length: {slice_len}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\nX-LMFlow-Mtime-Ms: {mtime_ms}\r\nX-LMFlow-Duration-Ms: {duration_ms}\r\n\r\n"
                );
                stream.write_all(resp.as_bytes())?;
                if !head_only {
                    stream.write_all(&body)?;
                }
                return stream.flush();
            }
            None => {
                let content_range = format!("bytes */{total_len}");
                return write_response(
                    stream,
                    "416 Range Not Satisfiable",
                    "application/json; charset=utf-8",
                    b"{\"error\":\"invalid byte range\"}",
                    head_only,
                    &[
                        ("Cache-Control", "no-store"),
                        ("Content-Range", &content_range),
                    ],
                );
            }
        }
    }

    let mut body = Vec::new();
    if !head_only {
        file.seek(SeekFrom::Start(0))?;
        body.reserve(total_len as usize);
        file.take(total_len).read_to_end(&mut body)?;
    }
    let content_len = if head_only {
        total_len as usize
    } else {
        body.len()
    };
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nAccept-Ranges: bytes\r\nContent-Length: {content_len}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\nX-LMFlow-Mtime-Ms: {mtime_ms}\r\nX-LMFlow-Duration-Ms: {duration_ms}\r\n\r\n"
    );
    stream.write_all(resp.as_bytes())?;
    if !head_only {
        stream.write_all(&body)?;
    }
    stream.flush()
}

pub fn parse_single_byte_range(header: &str, total_len: u64) -> Option<(u64, u64)> {
    if total_len == 0 {
        return None;
    }
    let spec = header.trim().strip_prefix("bytes=")?;
    if spec.contains(',') {
        return None;
    }
    let (raw_start, raw_end) = spec.split_once('-')?;
    let raw_start = raw_start.trim();
    let raw_end = raw_end.trim();
    if raw_start.is_empty() {
        // Suffix byte range: bytes=-N
        let suffix: u64 = raw_end.parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = total_len.saturating_sub(suffix);
        return Some((start, total_len - 1));
    }
    let start: u64 = raw_start.parse().ok()?;
    if start >= total_len {
        return None;
    }
    let end = if raw_end.is_empty() {
        total_len - 1
    } else {
        let parsed: u64 = raw_end.parse().ok()?;
        parsed.min(total_len - 1)
    };
    (start <= end).then_some((start, end))
}

/// Remove any finished MJPEG relay thread handles so long-running sessions never leak handles.
pub fn reap_finished_threads(handles: &mut Vec<JoinHandle<()>>) {
    let mut i = 0;
    while i < handles.len() {
        if handles[i].is_finished() {
            let h = handles.swap_remove(i);
            let _ = h.join();
        } else {
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    fn temp_test_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "lmflow_ui_preview_test_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolve_loopback_host_blocks_ssrf_and_allows_loopback() {
        assert_eq!(
            resolve_loopback_host(""),
            Some(IpAddr::V4(Ipv4Addr::LOCALHOST))
        );
        assert_eq!(
            resolve_loopback_host("127.0.0.1"),
            Some(IpAddr::V4(Ipv4Addr::LOCALHOST))
        );
        assert_eq!(
            resolve_loopback_host("localhost"),
            Some(IpAddr::V4(Ipv4Addr::LOCALHOST))
        );
        assert_eq!(
            resolve_loopback_host("LOCALHOST"),
            Some(IpAddr::V4(Ipv4Addr::LOCALHOST))
        );
        assert_eq!(
            resolve_loopback_host("0.0.0.0"),
            Some(IpAddr::V4(Ipv4Addr::LOCALHOST))
        );
        assert_eq!(
            resolve_loopback_host("::1"),
            Some(IpAddr::V6(Ipv6Addr::LOCALHOST))
        );
        assert_eq!(
            resolve_loopback_host("[::1]"),
            Some(IpAddr::V6(Ipv6Addr::LOCALHOST))
        );
        assert_eq!(
            resolve_loopback_host("::"),
            Some(IpAddr::V6(Ipv6Addr::LOCALHOST))
        );
        assert_eq!(
            resolve_loopback_host("127.0.0.42"),
            Some(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 42)))
        );

        for forbidden in [
            "169.254.169.254",
            "10.0.0.1",
            "192.168.1.10",
            "8.8.8.8",
            "example.com",
            "metadata.google.internal",
            "::ffff:10.0.0.1",
        ] {
            assert_eq!(
                resolve_loopback_host(forbidden),
                None,
                "must reject non-loopback host {forbidden}"
            );
        }
    }

    #[test]
    fn discover_preview_sources_covers_supported_kernels_blocks_and_guards() {
        let cfg = GraphConfig::from_yaml(
            r#"
nodes:
  - name: cam_live
    kernel: MjpegHttpSink
    input_ports: [frame]
    options:
      bind: 127.0.0.1
      port: 18081
      title: "Desk Camera"
  - name: cam_ephemeral
    kernel: MjpegHttpSink
    input_ports: [frame]
    options:
      port: 0
      port_file: "/tmp/mjpeg.port"
  - name: cam_ssrf_blocked
    kernel: MjpegHttpSink
    input_ports: [frame]
    options:
      bind: 169.254.169.254
      port: 80
  - name: img_in
    kernel: ImageRead
    output_ports: [frame]
    options:
      path: "./desk.jpg"
  - name: img_in_non_source_ignored
    kernel: ImageRead
    input_ports: [path_in]
    output_ports: [frame]
    options:
      path: "./ignored.jpg"
  - name: img_out
    kernel: ImageWrite
    input_ports: [frame]
    options:
      path: "./out.png"
  - name: img_bad_ext_ignored
    kernel: ImageWrite
    input_ports: [frame]
    options:
      path: "./secret.txt"
  - name: vlm_sink
    kernel: TextStreamSink
    input_ports: [tokens]
    options:
      path: "./vlm.jsonl"
      format: jsonl
  - name: asr_sink
    kernel: TranscriptSink
    input_ports: [transcript]
    options:
      output_path: "./asr.txt"
  - name: det_sink
    kernel: OnnxJsonSink
    input_ports: [dets]
    options:
      output_path: "./dets.jsonl"
  - name: wav_in
    kernel: WavAudioSource
    output_ports: [pcm]
    options:
      path: "./question.wav"
  - name: wav_out
    kernel: WavAudioSink
    input_ports: [pcm]
    options:
      output_path: "./reply.wav"
  - name: playback_wav
    kernel: AudioPlaybackSink
    input_ports: [pcm]
    options:
      backend: wav
      output_wav: "./play.wav"
  - name: playback_alsa_ignored
    kernel: AudioPlaybackSink
    input_ports: [pcm]
    options:
      backend: alsa
      output_wav: "./ignored.wav"
  - name: numeric_sink_ignored
    kernel: FileSink
    input_ports: [num]
    options:
      path: "./numbers.txt"
  - name: pipe
    input_ports: [in]
    block:
      - name: save_stage
        kernel: ImageWrite
        input_ports: [in]
        options:
          path: "./stage.webp"
"#,
        )
        .unwrap();

        let sources = discover_preview_sources(&cfg);
        let summary: Vec<(&str, PreviewKind, &str)> = sources
            .iter()
            .map(|s| (s.node.as_str(), s.kind(), s.role))
            .collect();

        assert_eq!(
            summary,
            vec![
                ("cam_live", PreviewKind::VideoMjpeg, "output"),
                ("cam_ephemeral", PreviewKind::VideoMjpeg, "output"),
                ("img_in", PreviewKind::ImageFile, "input"),
                ("img_out", PreviewKind::ImageFile, "output"),
                ("vlm_sink", PreviewKind::TextStream, "output"),
                ("asr_sink", PreviewKind::TextStream, "output"),
                ("det_sink", PreviewKind::TextStream, "output"),
                ("wav_in", PreviewKind::AudioWav, "input"),
                ("wav_out", PreviewKind::AudioWav, "output"),
                ("playback_wav", PreviewKind::AudioWav, "output"),
                ("pipe/save_stage", PreviewKind::ImageFile, "output"),
            ]
        );

        assert_eq!(sources[0].title, "Desk Camera");
        // Verify block stage URL encodes slash as %2F and leaks no local paths.
        let stage_desc = sources.last().unwrap().descriptor_json();
        assert_eq!(
            stage_desc["frame_url"],
            "/api/preview/pipe%2Fsave_stage/frame"
        );
        let desc_str = stage_desc.to_string();
        assert!(!desc_str.contains("stage.webp"));
    }

    #[test]
    fn parse_preview_path_handles_encoded_nodes_and_rejects_malformed() {
        assert_eq!(
            parse_preview_path("/api/preview/cam/stream"),
            Some(Ok(("cam".into(), PreviewAction::Stream)))
        );
        assert_eq!(
            parse_preview_path("/api/preview/pipe%2Fsave_stage/frame"),
            Some(Ok(("pipe/save_stage".into(), PreviewAction::Frame)))
        );
        assert_eq!(
            parse_preview_path("/api/preview/vlm_sink/text"),
            Some(Ok(("vlm_sink".into(), PreviewAction::Text)))
        );
        assert_eq!(
            parse_preview_path("/api/preview/wav_out/audio"),
            Some(Ok(("wav_out".into(), PreviewAction::Audio)))
        );
        assert!(matches!(
            parse_preview_path("/api/preview//frame"),
            Some(Err(_))
        ));
        assert!(matches!(
            parse_preview_path("/api/preview/%ZZ/text"),
            Some(Err(_))
        ));
        assert_eq!(parse_preview_path("/api/preview/cam/delete"), None);
        assert_eq!(parse_preview_path("/api/snapshot"), None);
    }

    #[test]
    fn parse_single_byte_range_handles_valid_and_invalid_specs() {
        assert_eq!(parse_single_byte_range("bytes=0-99", 500), Some((0, 99)));
        assert_eq!(parse_single_byte_range("bytes=100-", 500), Some((100, 499)));
        assert_eq!(parse_single_byte_range("bytes=-50", 500), Some((450, 499)));
        assert_eq!(parse_single_byte_range("bytes=0-9999", 500), Some((0, 499)));
        assert_eq!(parse_single_byte_range("bytes=500-510", 500), None);
        assert_eq!(parse_single_byte_range("bytes=100-50", 500), None);
        assert_eq!(parse_single_byte_range("bytes=0-1,2-3", 500), None);
        assert_eq!(parse_single_byte_range("bytes=-0", 500), None);
        assert_eq!(parse_single_byte_range("items=0-10", 500), None);
    }

    #[test]
    fn read_text_preview_assembles_jsonl_tokens_and_plain_lines() {
        let dir = temp_test_dir("text");
        let missing = dir.join("missing.jsonl");
        let res_missing = read_text_preview(&missing, "vlm", "TextStreamSink", "jsonl");
        assert_eq!(res_missing["exists"], false);

        let jsonl = dir.join("vlm.jsonl");
        fs::write(
            &jsonl,
            concat!(
                "{\"ts\":1,\"text\":\"Hello \",\"is_final\":false}\n",
                "{\"ts\":2,\"text\":\"world!\",\"is_final\":true}\n",
                "{\"ts\":3,\"text\":\"Next turn\",\"is_final\":true}\n"
            ),
        )
        .unwrap();
        let res_jsonl = read_text_preview(&jsonl, "vlm", "TextStreamSink", "jsonl");
        assert_eq!(res_jsonl["exists"], true);
        assert_eq!(res_jsonl["token_count"], 3);
        assert_eq!(res_jsonl["is_final"], true);
        assert_eq!(res_jsonl["text"], "Hello world!\nNext turn");

        let plain = dir.join("asr.txt");
        fs::write(&plain, "[0.0s] What is on my desk?\n").unwrap();
        let res_plain = read_text_preview(&plain, "asr", "TranscriptSink", "text");
        assert_eq!(res_plain["exists"], true);
        assert_eq!(res_plain["line_count"], 1);
        assert_eq!(res_plain["text"], "[0.0s] What is on my desk?");

        let _ = fs::remove_dir_all(&dir);
    }
}
