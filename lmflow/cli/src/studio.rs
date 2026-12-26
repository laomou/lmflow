use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::{collect_registered_kernels, is_valid_parameter_key, mask_placeholders};

const PROTOCOL_VERSION: u32 = 1;
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 8787;
const DEFAULT_STUDIO_URL: &str = "https://lmflow-ai.github.io/studio/";
const DEFAULT_MAX_UPLOAD_MB: u64 = 512;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_JSON_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_LOG_LINES: usize = 500;
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone)]
struct StudioConfig {
    host: String,
    port: u16,
    token: Option<String>,
    no_auth: bool,
    allowed_origins: Vec<String>,
    studio_url: String,
    open_browser: bool,
    work_dir: PathBuf,
    max_upload_bytes: u64,
    allow_host_paths: bool,
    json_output: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl JobStatus {
    fn as_str(self) -> &'static str {
        match self {
            JobStatus::Queued => "queued",
            JobStatus::Running => "running",
            JobStatus::Completed => "completed",
            JobStatus::Failed => "failed",
            JobStatus::Cancelled => "cancelled",
        }
    }

    fn is_terminal(self) -> bool {
        matches!(
            self,
            JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
        )
    }
}

#[derive(Debug, Clone)]
struct SseEvent {
    id: u64,
    event: String,
    data: String,
}

#[derive(Debug, Clone)]
struct UploadRecord {
    #[allow(dead_code)]
    id: String,
    filename: String,
    path: PathBuf,
    #[allow(dead_code)]
    bytes: u64,
    #[allow(dead_code)]
    media_type: String,
    #[allow(dead_code)]
    created_at_ms: u64,
}

struct JobRecord {
    id: String,
    pipeline: String,
    status: JobStatus,
    created_at_ms: u64,
    started_at_ms: Option<u64>,
    finished_at_ms: Option<u64>,
    elapsed_ms: Option<u64>,
    progress: Option<f64>,
    message: String,
    job_dir: PathBuf,
    output_name: String,
    output_path: PathBuf,
    trace_path: PathBuf,
    diag_dot_path: PathBuf,
    logs: Vec<String>,
    summary: Option<Value>,
    diagnostics: Vec<Value>,
    events: Vec<SseEvent>,
    next_event_id: u64,
    cancel_flag: Arc<AtomicBool>,
}

impl JobRecord {
    fn push_event(&mut self, event: &str, payload: Value) {
        self.next_event_id += 1;
        self.events.push(SseEvent {
            id: self.next_event_id,
            event: event.to_string(),
            data: payload.to_string(),
        });
    }

    fn push_log(&mut self, line: String) {
        if self.logs.len() >= MAX_LOG_LINES {
            self.logs.remove(0);
        }
        self.logs.push(line.clone());
        self.push_event(
            "log",
            json!({
                "job_id": self.id,
                "line": line,
                "ts_ms": now_unix_ms(),
            }),
        );
    }

    fn to_json(&self) -> Value {
        let output_meta = fs::metadata(&self.output_path).ok();
        let output_available = output_meta
            .as_ref()
            .is_some_and(|m| m.is_file() && m.len() > 0);
        let output_bytes = output_meta.map(|m| m.len()).unwrap_or(0);
        let content_type = guess_content_type(&self.output_name);

        json!({
            "ok": self.status != JobStatus::Failed,
            "job_id": self.id,
            "pipeline": self.pipeline,
            "status": self.status.as_str(),
            "created_at_ms": self.created_at_ms,
            "started_at_ms": self.started_at_ms,
            "finished_at_ms": self.finished_at_ms,
            "elapsed_ms": self.elapsed_ms,
            "progress": self.progress,
            "message": self.message,
            "logs": self.logs,
            "summary": self.summary,
            "diagnostics": self.diagnostics,
            "output": {
                "available": output_available,
                "filename": self.output_name,
                "bytes": output_bytes,
                "content_type": content_type,
                "url": format!("/v1/jobs/{}/output", self.id),
            },
            "artifacts": {
                "trace_available": self.trace_path.is_file(),
                "diag_dot_available": self.diag_dot_path.is_file(),
            }
        })
    }
}

type SharedJob = Arc<(Mutex<JobRecord>, Condvar)>;

struct SharedState {
    config: StudioConfig,
    token: Option<String>,
    executable: PathBuf,
    kernels: Vec<Value>,
    has_ffmpeg: bool,
    has_ffprobe: bool,
    uploads: Mutex<HashMap<String, UploadRecord>>,
    jobs: Mutex<HashMap<String, SharedJob>>,
    next_id: AtomicU64,
    shutdown: Arc<AtomicBool>,
}

impl SharedState {
    fn next_unique_id(&self, prefix: &str) -> String {
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let suffix = generate_random_hex(4);
        format!("{prefix}_{seq}_{suffix}")
    }
}

pub(crate) fn studio_usage() -> &'static str {
    "usage: lmflow studio [--host <addr>] [--port <port>] [--token <secret> | --no-auth] [--allow-origin <origin>] [--studio-url <url>] [--open] [--work-dir <dir>] [--max-upload-mb <mb>] [--allow-host-paths] [--json]"
}

pub(crate) fn run_studio(args: &[String]) -> ExitCode {
    let mut config = match parse_studio_args(args) {
        Ok(Some(config)) => config,
        Ok(None) => return ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{}", studio_usage());
            eprintln!("lmflow studio: {msg}");
            return ExitCode::from(2);
        }
    };

    let kernels = match collect_registered_kernels(false) {
        Ok(k) => k,
        Err(error) => {
            eprintln!("lmflow studio: failed to inspect kernels: {error}");
            return ExitCode::from(1);
        }
    };

    if let Err(error) = fs::create_dir_all(&config.work_dir) {
        eprintln!(
            "lmflow studio: cannot create work directory {}: {error}",
            config.work_dir.display()
        );
        return ExitCode::from(1);
    }
    if let Ok(canonical) = fs::canonicalize(&config.work_dir) {
        config.work_dir = canonical;
    }

    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(error) => {
            eprintln!("lmflow studio: failed to bind {bind_addr}: {error}");
            return ExitCode::from(1);
        }
    };
    if let Err(error) = listener.set_nonblocking(true) {
        eprintln!("lmflow studio: failed to configure listener: {error}");
        return ExitCode::from(1);
    }

    let local_addr = match listener.local_addr() {
        Ok(addr) => addr,
        Err(error) => {
            eprintln!("lmflow studio: failed to query local address: {error}");
            return ExitCode::from(1);
        }
    };

    let token = if config.no_auth {
        None
    } else {
        Some(
            config
                .token
                .clone()
                .unwrap_or_else(|| generate_random_hex(16)),
        )
    };

    let executable = env::current_exe().unwrap_or_else(|_| PathBuf::from("lmflow"));
    let has_ffmpeg = probe_command("ffmpeg", &["-version"]);
    let has_ffprobe = probe_command("ffprobe", &["-version"]);

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_flag = Arc::clone(&shutdown);
    if let Err(error) = ctrlc::set_handler(move || {
        shutdown_flag.store(true, Ordering::SeqCst);
    }) {
        eprintln!("lmflow studio: warning: could not install Ctrl-C handler: {error}");
    }

    let display_host = match local_addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => "127.0.0.1".to_string(),
        IpAddr::V6(ip) if ip.is_unspecified() => "[::1]".to_string(),
        IpAddr::V6(ip) => format!("[{ip}]"),
        IpAddr::V4(ip) => ip.to_string(),
    };
    let endpoint = format!("http://{display_host}:{}", local_addr.port());
    let paired_url = build_paired_studio_url(&config.studio_url, &endpoint, token.as_deref());

    let state = Arc::new(SharedState {
        config: config.clone(),
        token: token.clone(),
        executable,
        kernels,
        has_ffmpeg,
        has_ffprobe,
        uploads: Mutex::new(HashMap::new()),
        jobs: Mutex::new(HashMap::new()),
        next_id: AtomicU64::new(0),
        shutdown: Arc::clone(&shutdown),
    });

    if config.json_output {
        println!(
            "{}",
            json!({
                "ok": true,
                "protocol_version": PROTOCOL_VERSION,
                "version": env!("CARGO_PKG_VERSION"),
                "host": local_addr.ip().to_string(),
                "port": local_addr.port(),
                "endpoint": endpoint,
                "token": token,
                "auth_required": token.is_some(),
                "studio_url": paired_url,
                "work_dir": config.work_dir.to_string_lossy(),
                "kernels": state.kernels.len(),
                "tools": {
                    "ffmpeg": has_ffmpeg,
                    "ffprobe": has_ffprobe,
                }
            })
        );
        let _ = io::stdout().flush();
    } else {
        println!("LMFlow Studio Engine v{}", env!("CARGO_PKG_VERSION"));
        println!("  Listening : {endpoint} (bound {local_addr})");
        match &token {
            Some(tok) => println!("  Token     : {tok}"),
            None => println!("  Auth      : disabled (--no-auth)"),
        }
        println!(
            "  Kernels   : {} registered | FFmpeg: {}",
            state.kernels.len(),
            if has_ffmpeg { "available" } else { "not found" }
        );
        println!("  Work dir  : {}", config.work_dir.display());
        println!();
        println!("Open in browser (auto-connects):");
        println!("  {paired_url}");
        println!();
        println!("Press Ctrl-C to stop.");
        let _ = io::stdout().flush();
    }

    if config.open_browser {
        try_open_browser(&paired_url);
    }

    while !shutdown.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, peer)) => {
                let state = Arc::clone(&state);
                thread::spawn(move || {
                    handle_connection(stream, peer, state);
                });
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(35));
            }
            Err(error) => {
                if !shutdown.load(Ordering::SeqCst) {
                    eprintln!("lmflow studio: accept error: {error}");
                }
                thread::sleep(Duration::from_millis(50));
            }
        }
    }

    if let Ok(jobs) = state.jobs.lock() {
        for entry in jobs.values() {
            if let Ok(job) = entry.0.lock() {
                job.cancel_flag.store(true, Ordering::SeqCst);
            }
            entry.1.notify_all();
        }
    }

    ExitCode::SUCCESS
}

fn parse_studio_args(args: &[String]) -> std::result::Result<Option<StudioConfig>, String> {
    let mut host = DEFAULT_HOST.to_string();
    let mut port = DEFAULT_PORT;
    let mut token = None;
    let mut no_auth = false;
    let mut allowed_origins = Vec::new();
    let mut studio_url = DEFAULT_STUDIO_URL.to_string();
    let mut open_browser = false;
    let mut work_dir = None;
    let mut max_upload_mb = DEFAULT_MAX_UPLOAD_MB;
    let mut allow_host_paths = false;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", studio_usage());
                return Ok(None);
            }
            "--host" => {
                let val = next_value(args, &mut i, "--host")?;
                host = val.to_string();
            }
            "--port" => {
                let val = next_value(args, &mut i, "--port")?;
                port = val
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --port value `{val}`"))?;
            }
            "--token" => {
                let val = next_value(args, &mut i, "--token")?;
                if val.trim().is_empty() {
                    return Err("--token cannot be empty".into());
                }
                token = Some(val.to_string());
            }
            "--no-auth" => no_auth = true,
            "--allow-origin" => {
                let val = next_value(args, &mut i, "--allow-origin")?;
                allowed_origins.push(val.trim_end_matches('/').to_string());
            }
            "--studio-url" => {
                let val = next_value(args, &mut i, "--studio-url")?;
                studio_url = val.to_string();
            }
            "--open" => open_browser = true,
            "--work-dir" => {
                let val = next_value(args, &mut i, "--work-dir")?;
                work_dir = Some(PathBuf::from(val));
            }
            "--max-upload-mb" => {
                let val = next_value(args, &mut i, "--max-upload-mb")?;
                max_upload_mb = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --max-upload-mb value `{val}`"))?;
                if max_upload_mb == 0 {
                    return Err("--max-upload-mb must be greater than 0".into());
                }
            }
            "--allow-host-paths" => allow_host_paths = true,
            "--json" => json_output = true,
            _ if arg.starts_with("--host=") => host = arg["--host=".len()..].to_string(),
            _ if arg.starts_with("--port=") => {
                let val = &arg["--port=".len()..];
                port = val
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --port value `{val}`"))?;
            }
            _ if arg.starts_with("--token=") => {
                let val = &arg["--token=".len()..];
                if val.trim().is_empty() {
                    return Err("--token cannot be empty".into());
                }
                token = Some(val.to_string());
            }
            _ if arg.starts_with("--allow-origin=") => {
                let val = &arg["--allow-origin=".len()..];
                allowed_origins.push(val.trim_end_matches('/').to_string());
            }
            _ if arg.starts_with("--studio-url=") => {
                studio_url = arg["--studio-url=".len()..].to_string();
            }
            _ if arg.starts_with("--work-dir=") => {
                work_dir = Some(PathBuf::from(&arg["--work-dir=".len()..]));
            }
            _ if arg.starts_with("--max-upload-mb=") => {
                let val = &arg["--max-upload-mb=".len()..];
                max_upload_mb = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --max-upload-mb value `{val}`"))?;
                if max_upload_mb == 0 {
                    return Err("--max-upload-mb must be greater than 0".into());
                }
            }
            _ => return Err(format!("unexpected argument `{arg}`")),
        }
        i += 1;
    }

    if no_auth && token.is_some() {
        return Err("--no-auth and --token are mutually exclusive".into());
    }

    let work_dir = work_dir
        .unwrap_or_else(|| env::temp_dir().join(format!("lmflow-studio-{}", std::process::id())));

    Ok(Some(StudioConfig {
        host,
        port,
        token,
        no_auth,
        allowed_origins,
        studio_url,
        open_browser,
        work_dir,
        max_upload_bytes: max_upload_mb.saturating_mul(1024 * 1024),
        allow_host_paths,
        json_output,
    }))
}

fn next_value<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
) -> std::result::Result<&'a str, String> {
    let val = args
        .get(*i + 1)
        .ok_or_else(|| format!("missing value for option `{flag}`"))?;
    *i += 1;
    Ok(val.as_str())
}

struct HttpRequestHead {
    method: String,
    path: String,
    query: HashMap<String, String>,
    headers: BTreeMap<String, String>,
    content_length: u64,
    leftover: Vec<u8>,
}

fn read_http_head(stream: &mut TcpStream) -> io::Result<Option<HttpRequestHead>> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "request headers too large",
            ));
        }
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "incomplete HTTP request headers",
            ));
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let head_bytes = &buf[..header_end];
    let leftover = buf[header_end + 4..].to_vec();
    let head_str = std::str::from_utf8(head_bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8 headers"))?;

    let mut lines = head_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty request line"))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing HTTP method"))?
        .to_ascii_uppercase();
    let target = parts
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing HTTP target"))?;

    let (raw_path, raw_query) = match target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (target, None),
    };
    let path = percent_decode(raw_path);
    let query = raw_query.map(parse_query_string).unwrap_or_default();

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_length = match headers.get("content-length") {
        Some(v) => v.parse::<u64>().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "invalid Content-Length header")
        })?,
        None => 0,
    };

    Ok(Some(HttpRequestHead {
        method,
        path,
        query,
        headers,
        content_length,
        leftover,
    }))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn handle_connection(mut stream: TcpStream, _peer: SocketAddr, state: Arc<SharedState>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

    let head = match read_http_head(&mut stream) {
        Ok(Some(head)) => head,
        Ok(None) => return,
        Err(error) => {
            let _ = send_json_response(
                &mut stream,
                400,
                "Bad Request",
                None,
                &json!({ "ok": false, "error": error.to_string() }),
            );
            return;
        }
    };

    let origin = head.headers.get("origin").map(|s| s.as_str());
    let cors_origin = match origin {
        Some(orig) => {
            if is_origin_allowed(orig, &state.config.allowed_origins) {
                Some(orig.to_string())
            } else {
                let _ = send_json_response(
                    &mut stream,
                    403,
                    "Forbidden",
                    None,
                    &json!({
                        "ok": false,
                        "error": format!("origin `{orig}` is not in the allowed origins list")
                    }),
                );
                return;
            }
        }
        None => None,
    };

    if head.method == "OPTIONS" {
        let _ = send_preflight_response(&mut stream, cors_origin.as_deref());
        return;
    }

    if head.method == "GET" && head.path == "/v1/health" {
        let _ = send_json_response(
            &mut stream,
            200,
            "OK",
            cors_origin.as_deref(),
            &json!({
                "ok": true,
                "service": "lmflow-studio",
                "protocol_version": PROTOCOL_VERSION,
                "version": env!("CARGO_PKG_VERSION"),
                "auth_required": state.token.is_some(),
            }),
        );
        return;
    }

    if !is_authorized(&head, state.token.as_deref()) {
        let _ = send_json_response(
            &mut stream,
            401,
            "Unauthorized",
            cors_origin.as_deref(),
            &json!({
                "ok": false,
                "error": "missing or invalid studio token; pass Authorization: Bearer <token> or ?token=<token>"
            }),
        );
        return;
    }

    if head
        .headers
        .get("expect")
        .is_some_and(|v| v.eq_ignore_ascii_case("100-continue"))
    {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let path = head.path.as_str();
    match (head.method.as_str(), path) {
        ("GET", "/v1/capabilities") => {
            handle_capabilities(&mut stream, cors_origin.as_deref(), &state);
        }
        ("POST", "/v1/check-config") => {
            handle_check_config(&mut stream, &head, cors_origin.as_deref(), &state);
        }
        ("POST", "/v1/uploads") => {
            handle_upload(&mut stream, &head, cors_origin.as_deref(), &state);
        }
        ("POST", "/v1/jobs") => {
            handle_create_job(&mut stream, &head, cors_origin.as_deref(), &state);
        }
        ("GET", "/v1/jobs") => {
            handle_list_jobs(&mut stream, cors_origin.as_deref(), &state);
        }
        _ if path.starts_with("/v1/jobs/") => {
            handle_job_subroute(&mut stream, &head, cors_origin.as_deref(), &state);
        }
        _ => {
            let _ = send_json_response(
                &mut stream,
                404,
                "Not Found",
                cors_origin.as_deref(),
                &json!({ "ok": false, "error": format!("unknown route: {} {}", head.method, head.path) }),
            );
        }
    }
}

fn handle_capabilities(stream: &mut TcpStream, cors_origin: Option<&str>, state: &SharedState) {
    let active_jobs = state
        .jobs
        .lock()
        .map(|jobs| {
            jobs.values()
                .filter(|entry| {
                    entry
                        .0
                        .lock()
                        .map(|j| !j.status.is_terminal())
                        .unwrap_or(false)
                })
                .count()
        })
        .unwrap_or(0);

    let _ = send_json_response(
        stream,
        200,
        "OK",
        cors_origin,
        &json!({
            "ok": true,
            "protocol_version": PROTOCOL_VERSION,
            "version": env!("CARGO_PKG_VERSION"),
            "os": env::consts::OS,
            "arch": env::consts::ARCH,
            "kernels": state.kernels,
            "tools": {
                "ffmpeg": state.has_ffmpeg,
                "ffprobe": state.has_ffprobe,
            },
            "max_upload_mb": state.config.max_upload_bytes / (1024 * 1024),
            "active_jobs": active_jobs,
        }),
    );
}

fn handle_check_config(
    stream: &mut TcpStream,
    head: &HttpRequestHead,
    cors_origin: Option<&str>,
    state: &SharedState,
) {
    let body = match read_bounded_body(stream, head, MAX_JSON_BODY_BYTES) {
        Ok(b) => b,
        Err((code, msg)) => {
            let _ = send_json_response(
                stream,
                code,
                status_text(code),
                cors_origin,
                &json!({ "ok": false, "error": msg }),
            );
            return;
        }
    };
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(error) => {
            let _ = send_json_response(
                stream,
                400,
                "Bad Request",
                cors_origin,
                &json!({ "ok": false, "error": format!("invalid JSON body: {error}") }),
            );
            return;
        }
    };

    let Some(yaml) = req.get("yaml").and_then(Value::as_str) else {
        let _ = send_json_response(
            stream,
            400,
            "Bad Request",
            cors_origin,
            &json!({ "ok": false, "error": "missing string field `yaml`" }),
        );
        return;
    };

    let check_dir = state.config.work_dir.join(state.next_unique_id("check"));
    if let Err(error) = fs::create_dir_all(&check_dir) {
        let _ = send_json_response(
            stream,
            500,
            "Internal Server Error",
            cors_origin,
            &json!({ "ok": false, "error": format!("failed to create check dir: {error}") }),
        );
        return;
    }

    let yaml_path = check_dir.join("graph.yaml");
    let _ = fs::write(&yaml_path, yaml);

    let mut cmd = Command::new(&state.executable);
    cmd.arg("check-config").arg(&yaml_path).arg("--json");
    if let Some(params_obj) = req.get("params").and_then(Value::as_object) {
        if !params_obj.is_empty() {
            cmd.arg("--");
            for (k, v) in params_obj {
                if !is_valid_parameter_key(k) {
                    let _ = fs::remove_dir_all(&check_dir);
                    let _ = send_json_response(
                        stream,
                        400,
                        "Bad Request",
                        cors_origin,
                        &json!({ "ok": false, "error": format!("invalid task parameter key `{k}`") }),
                    );
                    return;
                }
                cmd.arg(format!("{k}={}", json_scalar_to_param(v)));
            }
        }
    }

    let output = cmd.output();
    let _ = fs::remove_dir_all(&check_dir);

    match output {
        Ok(out) => {
            if let Ok(parsed) = serde_json::from_slice::<Value>(&out.stdout) {
                let code = if out.status.success() { 200 } else { 422 };
                let _ = send_json_response(stream, code, status_text(code), cors_origin, &parsed);
            } else {
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                let _ = send_json_response(
                    stream,
                    422,
                    "Unprocessable Entity",
                    cors_origin,
                    &json!({ "ok": false, "error": stderr }),
                );
            }
        }
        Err(error) => {
            let _ = send_json_response(
                stream,
                500,
                "Internal Server Error",
                cors_origin,
                &json!({ "ok": false, "error": format!("failed to run check-config: {error}") }),
            );
        }
    }
}

fn handle_upload(
    stream: &mut TcpStream,
    head: &HttpRequestHead,
    cors_origin: Option<&str>,
    state: &SharedState,
) {
    if head.content_length == 0 {
        let _ = send_json_response(
            stream,
            400,
            "Bad Request",
            cors_origin,
            &json!({ "ok": false, "error": "upload requires a non-empty Content-Length body" }),
        );
        return;
    }
    if head.content_length > state.config.max_upload_bytes {
        let _ = send_json_response(
            stream,
            413,
            "Payload Too Large",
            cors_origin,
            &json!({
                "ok": false,
                "error": format!(
                    "upload exceeds limit of {} MB",
                    state.config.max_upload_bytes / (1024 * 1024)
                )
            }),
        );
        return;
    }

    let raw_name = head
        .headers
        .get("x-file-name")
        .or_else(|| head.query.get("filename"))
        .map(|s| percent_decode(s))
        .unwrap_or_else(|| "upload.bin".to_string());
    let safe_name = sanitize_filename(&raw_name, "upload.bin");
    let media_type = head
        .headers
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| guess_content_type(&safe_name).to_string());

    let upload_id = state.next_unique_id("up");
    let uploads_dir = state.config.work_dir.join("uploads");
    if let Err(error) = fs::create_dir_all(&uploads_dir) {
        let _ = send_json_response(
            stream,
            500,
            "Internal Server Error",
            cors_origin,
            &json!({ "ok": false, "error": format!("cannot create uploads dir: {error}") }),
        );
        return;
    }

    let dest_path = uploads_dir.join(format!("{upload_id}_{safe_name}"));
    let mut file = match File::create(&dest_path) {
        Ok(f) => f,
        Err(error) => {
            let _ = send_json_response(
                stream,
                500,
                "Internal Server Error",
                cors_origin,
                &json!({ "ok": false, "error": format!("cannot create upload file: {error}") }),
            );
            return;
        }
    };

    let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));

    let written = match stream_body_to_writer(stream, head, &mut file) {
        Ok(n) => n,
        Err(error) => {
            let _ = fs::remove_file(&dest_path);
            let _ = send_json_response(
                stream,
                400,
                "Bad Request",
                cors_origin,
                &json!({ "ok": false, "error": format!("upload stream interrupted: {error}") }),
            );
            return;
        }
    };
    let _ = file.flush();

    let record = UploadRecord {
        id: upload_id.clone(),
        filename: safe_name.clone(),
        path: dest_path,
        bytes: written,
        media_type: media_type.clone(),
        created_at_ms: now_unix_ms(),
    };
    if let Ok(mut uploads) = state.uploads.lock() {
        uploads.insert(upload_id.clone(), record);
    }

    let _ = send_json_response(
        stream,
        201,
        "Created",
        cors_origin,
        &json!({
            "ok": true,
            "upload_id": upload_id,
            "filename": safe_name,
            "bytes": written,
            "media_type": media_type,
        }),
    );
}

fn handle_create_job(
    stream: &mut TcpStream,
    head: &HttpRequestHead,
    cors_origin: Option<&str>,
    state: &Arc<SharedState>,
) {
    let body = match read_bounded_body(stream, head, MAX_JSON_BODY_BYTES) {
        Ok(b) => b,
        Err((code, msg)) => {
            let _ = send_json_response(
                stream,
                code,
                status_text(code),
                cors_origin,
                &json!({ "ok": false, "error": msg }),
            );
            return;
        }
    };

    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(error) => {
            let _ = send_json_response(
                stream,
                400,
                "Bad Request",
                cors_origin,
                &json!({ "ok": false, "error": format!("invalid JSON body: {error}") }),
            );
            return;
        }
    };

    let Some(yaml) = req.get("yaml").and_then(Value::as_str) else {
        let _ = send_json_response(
            stream,
            400,
            "Bad Request",
            cors_origin,
            &json!({ "ok": false, "error": "missing string field `yaml`" }),
        );
        return;
    };

    if !state.config.allow_host_paths {
        if let Err(msg) = validate_sandboxed_yaml(yaml) {
            let _ = send_json_response(
                stream,
                400,
                "Bad Request",
                cors_origin,
                &json!({ "ok": false, "error": msg }),
            );
            return;
        }
    }

    let pipeline = req
        .get("pipeline")
        .and_then(Value::as_str)
        .unwrap_or("custom")
        .to_string();

    let output_name = sanitize_filename(
        req.get("output_name")
            .and_then(Value::as_str)
            .unwrap_or("output.bin"),
        "output.bin",
    );

    let mut params = BTreeMap::new();
    if let Some(obj) = req.get("params").and_then(Value::as_object) {
        for (k, v) in obj {
            if !is_valid_parameter_key(k) {
                let _ = send_json_response(
                    stream,
                    400,
                    "Bad Request",
                    cors_origin,
                    &json!({ "ok": false, "error": format!("invalid task parameter key `{k}`") }),
                );
                return;
            }
            if !state.config.allow_host_paths && (k == "input" || k == "output") {
                continue;
            }
            params.insert(k.clone(), json_scalar_to_param(v));
        }
    }

    let upload_record = if let Some(upload_id) = req.get("upload_id").and_then(Value::as_str) {
        match state
            .uploads
            .lock()
            .ok()
            .and_then(|u| u.get(upload_id).cloned())
        {
            Some(rec) => Some(rec),
            None => {
                let _ = send_json_response(
                    stream,
                    404,
                    "Not Found",
                    cors_origin,
                    &json!({ "ok": false, "error": format!("unknown upload_id `{upload_id}`") }),
                );
                return;
            }
        }
    } else {
        None
    };

    let job_id = state.next_unique_id("job");
    let job_dir = state.config.work_dir.join(&job_id);
    if let Err(error) = fs::create_dir_all(&job_dir) {
        let _ = send_json_response(
            stream,
            500,
            "Internal Server Error",
            cors_origin,
            &json!({ "ok": false, "error": format!("cannot create job dir: {error}") }),
        );
        return;
    }

    if let Some(rec) = &upload_record {
        let input_dest = job_dir.join(&rec.filename);
        if let Err(error) = fs::hard_link(&rec.path, &input_dest)
            .or_else(|_| fs::copy(&rec.path, &input_dest).map(|_| ()))
        {
            let _ = fs::remove_dir_all(&job_dir);
            let _ = send_json_response(
                stream,
                500,
                "Internal Server Error",
                cors_origin,
                &json!({ "ok": false, "error": format!("cannot stage input file: {error}") }),
            );
            return;
        }
        if yaml.contains("${input}") {
            params.insert("input".into(), input_dest.to_string_lossy().into_owned());
        }
    }

    let output_path = job_dir.join(&output_name);
    if yaml.contains("${output}") && !params.contains_key("output") {
        params.insert("output".into(), output_path.to_string_lossy().into_owned());
    }

    let graph_path = job_dir.join("graph.yaml");
    if let Err(error) = fs::write(&graph_path, yaml) {
        let _ = fs::remove_dir_all(&job_dir);
        let _ = send_json_response(
            stream,
            500,
            "Internal Server Error",
            cors_origin,
            &json!({ "ok": false, "error": format!("cannot write graph.yaml: {error}") }),
        );
        return;
    }

    let trace_path = job_dir.join("trace.json");
    let diag_dot_path = job_dir.join("diag.dot");
    let want_trace = req.get("trace").and_then(Value::as_bool).unwrap_or(true);
    let want_diag_dot = req.get("diag_dot").and_then(Value::as_bool).unwrap_or(true);

    let mut record = JobRecord {
        id: job_id.clone(),
        pipeline: pipeline.clone(),
        status: JobStatus::Queued,
        created_at_ms: now_unix_ms(),
        started_at_ms: None,
        finished_at_ms: None,
        elapsed_ms: None,
        progress: Some(0.0),
        message: "Queued for execution".into(),
        job_dir: job_dir.clone(),
        output_name,
        output_path,
        trace_path: trace_path.clone(),
        diag_dot_path: diag_dot_path.clone(),
        logs: Vec::new(),
        summary: None,
        diagnostics: Vec::new(),
        events: Vec::new(),
        next_event_id: 0,
        cancel_flag: Arc::new(AtomicBool::new(false)),
    };
    record.push_event(
        "status",
        json!({
            "job_id": job_id,
            "status": "queued",
            "progress": 0.0,
            "message": "任务已进入队列",
        }),
    );

    let initial_snapshot = record.to_json();
    let entry = Arc::new((Mutex::new(record), Condvar::new()));
    if let Ok(mut jobs) = state.jobs.lock() {
        jobs.insert(job_id.clone(), Arc::clone(&entry));
    }

    let exec_state = Arc::clone(state);
    let exec_entry = Arc::clone(&entry);
    thread::spawn(move || {
        execute_job_worker(
            exec_state,
            exec_entry,
            graph_path,
            params,
            want_trace.then_some(trace_path),
            want_diag_dot.then_some(diag_dot_path),
        );
    });

    let _ = send_json_response(stream, 202, "Accepted", cors_origin, &initial_snapshot);
}

fn execute_job_worker(
    state: Arc<SharedState>,
    entry: Arc<(Mutex<JobRecord>, Condvar)>,
    graph_path: PathBuf,
    params: BTreeMap<String, String>,
    trace_path: Option<PathBuf>,
    diag_dot_path: Option<PathBuf>,
) {
    let cancel_flag = {
        let mut job = entry.0.lock().unwrap();
        if job.cancel_flag.load(Ordering::SeqCst) {
            job.status = JobStatus::Cancelled;
            job.finished_at_ms = Some(now_unix_ms());
            job.message = "Cancelled before start".into();
            let payload =
                json!({ "job_id": job.id, "status": "cancelled", "message": job.message });
            job.push_event("cancelled", payload);
            entry.1.notify_all();
            return;
        }
        job.status = JobStatus::Running;
        job.started_at_ms = Some(now_unix_ms());
        job.progress = Some(5.0);
        job.message = "正在启动 lmflow 引擎…".into();
        let payload = json!({
            "job_id": job.id,
            "status": "running",
            "progress": 5.0,
            "message": job.message,
        });
        job.push_event("status", payload);
        entry.1.notify_all();
        Arc::clone(&job.cancel_flag)
    };

    let started = Instant::now();
    let mut cmd = Command::new(&state.executable);
    cmd.arg("run").arg(&graph_path).arg("--json");
    if let Some(ref tp) = trace_path {
        cmd.arg("--trace").arg(tp);
    }
    if let Some(ref dp) = diag_dot_path {
        cmd.arg("--diag-dot").arg(dp);
    }
    if !params.is_empty() {
        cmd.arg("--");
        for (k, v) in &params {
            cmd.arg(format!("{k}={v}"));
        }
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(error) => {
            let mut job = entry.0.lock().unwrap();
            job.status = JobStatus::Failed;
            job.finished_at_ms = Some(now_unix_ms());
            job.elapsed_ms = Some(started.elapsed().as_millis() as u64);
            let msg = format!("无法启动 lmflow 进程: {error}");
            job.message = msg.clone();
            job.diagnostics.push(json!({ "message": msg, "code": -1 }));
            let payload = job.to_json();
            job.push_event("error", payload);
            entry.1.notify_all();
            return;
        }
    };

    let stdout_pipe = child.stdout.take();
    let stdout_handle = thread::spawn(move || -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(mut pipe) = stdout_pipe {
            let _ = pipe.read_to_end(&mut out);
        }
        out
    });

    let stderr_pipe = child.stderr.take();
    let stderr_entry = Arc::clone(&entry);
    let stderr_handle = thread::spawn(move || {
        if let Some(pipe) = stderr_pipe {
            let reader = BufReader::new(pipe);
            for line in reader.lines().map_while(std::result::Result::ok) {
                if let Ok(mut job) = stderr_entry.0.lock() {
                    if let Some(pct) = parse_progress_hint(&line) {
                        job.progress = Some(pct);
                        let payload = json!({
                            "job_id": job.id,
                            "progress": pct,
                            "message": line,
                        });
                        job.push_event("progress", payload);
                    }
                    job.push_log(line);
                }
                stderr_entry.1.notify_all();
            }
        }
    });

    let mut was_cancelled = false;
    let exit_status = loop {
        if cancel_flag.load(Ordering::SeqCst) || state.shutdown.load(Ordering::SeqCst) {
            was_cancelled = true;
            let _ = child.kill();
            break child.wait();
        }
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => thread::sleep(Duration::from_millis(40)),
            Err(error) => break Err(error),
        }
    };

    let stdout_bytes = stdout_handle.join().unwrap_or_default();
    let _ = stderr_handle.join();
    let elapsed_ms = started.elapsed().as_millis() as u64;

    let parsed_json: Option<Value> = serde_json::from_slice(&stdout_bytes).ok();

    let mut job = entry.0.lock().unwrap();
    job.finished_at_ms = Some(now_unix_ms());
    job.elapsed_ms = Some(elapsed_ms);

    if was_cancelled {
        job.status = JobStatus::Cancelled;
        job.message = "任务已取消".into();
        let payload = job.to_json();
        job.push_event("cancelled", payload);
        entry.1.notify_all();
        return;
    }

    match exit_status {
        Ok(status) if status.success() => {
            job.status = JobStatus::Completed;
            job.progress = Some(100.0);
            job.message = format!("执行完成 ({elapsed_ms} ms)");
            job.summary = parsed_json;
            let payload = job.to_json();
            job.push_event("done", payload);
        }
        Ok(status) => {
            job.status = JobStatus::Failed;
            if let Some(ref val) = parsed_json {
                if let Some(diags) = val.get("diagnostics").and_then(Value::as_array) {
                    job.diagnostics = diags.clone();
                } else if let Some(err_obj) = val.get("error") {
                    job.diagnostics.push(err_obj.clone());
                }
                job.summary = Some(val.clone());
            }
            let first_msg = job
                .diagnostics
                .first()
                .and_then(|d| d.get("message"))
                .and_then(Value::as_str)
                .map(|s| s.to_string())
                .or_else(|| job.logs.last().cloned())
                .unwrap_or_else(|| format!("lmflow exited with status {status}"));
            job.message = first_msg;
            let payload = job.to_json();
            job.push_event("error", payload);
        }
        Err(error) => {
            job.status = JobStatus::Failed;
            let msg = format!("等待 lmflow 进程出错: {error}");
            job.message = msg.clone();
            job.diagnostics.push(json!({ "message": msg, "code": -1 }));
            let payload = job.to_json();
            job.push_event("error", payload);
        }
    }
    entry.1.notify_all();
}

fn handle_list_jobs(stream: &mut TcpStream, cors_origin: Option<&str>, state: &SharedState) {
    let mut items = Vec::new();
    if let Ok(jobs) = state.jobs.lock() {
        for entry in jobs.values() {
            if let Ok(job) = entry.0.lock() {
                items.push(job.to_json());
            }
        }
    }
    items.sort_by(|a, b| {
        b["created_at_ms"]
            .as_u64()
            .cmp(&a["created_at_ms"].as_u64())
    });
    let _ = send_json_response(
        stream,
        200,
        "OK",
        cors_origin,
        &json!({ "ok": true, "jobs": items }),
    );
}

fn handle_job_subroute(
    stream: &mut TcpStream,
    head: &HttpRequestHead,
    cors_origin: Option<&str>,
    state: &SharedState,
) {
    let rest = &head.path["/v1/jobs/".len()..];
    let mut segs = rest.split('/').filter(|s| !s.is_empty());
    let Some(job_id) = segs.next() else {
        let _ = send_json_response(
            stream,
            404,
            "Not Found",
            cors_origin,
            &json!({ "ok": false, "error": "missing job id" }),
        );
        return;
    };
    if !is_valid_job_id(job_id) {
        let _ = send_json_response(
            stream,
            400,
            "Bad Request",
            cors_origin,
            &json!({ "ok": false, "error": "invalid job id" }),
        );
        return;
    }
    let sub = segs.next();
    if segs.next().is_some() {
        let _ = send_json_response(
            stream,
            404,
            "Not Found",
            cors_origin,
            &json!({ "ok": false, "error": "unknown job subroute" }),
        );
        return;
    }

    let entry = state
        .jobs
        .lock()
        .ok()
        .and_then(|jobs| jobs.get(job_id).cloned());
    let Some(entry) = entry else {
        let _ = send_json_response(
            stream,
            404,
            "Not Found",
            cors_origin,
            &json!({ "ok": false, "error": format!("unknown job `{job_id}`") }),
        );
        return;
    };

    match (head.method.as_str(), sub) {
        ("GET", None) => {
            let payload = entry.0.lock().unwrap().to_json();
            let _ = send_json_response(stream, 200, "OK", cors_origin, &payload);
        }
        ("DELETE", None) => {
            let purge = head
                .query
                .get("purge")
                .is_some_and(|v| v == "1" || v == "true");
            let (payload, job_dir) = {
                let mut job = entry.0.lock().unwrap();
                job.cancel_flag.store(true, Ordering::SeqCst);
                if !job.status.is_terminal() {
                    job.message = "正在取消任务…".into();
                }
                (job.to_json(), job.job_dir.clone())
            };
            entry.1.notify_all();
            if purge {
                let is_terminal = entry.0.lock().unwrap().status.is_terminal();
                if is_terminal {
                    let _ = fs::remove_dir_all(&job_dir);
                    if let Ok(mut jobs) = state.jobs.lock() {
                        jobs.remove(job_id);
                    }
                }
            }
            let _ = send_json_response(stream, 200, "OK", cors_origin, &payload);
        }
        ("GET", Some("events")) => {
            stream_job_sse(stream, cors_origin, &entry, &state.shutdown);
        }
        ("GET", Some("output")) => {
            let (output_path, output_name) = {
                let job = entry.0.lock().unwrap();
                (job.output_path.clone(), job.output_name.clone())
            };
            let download = head
                .query
                .get("download")
                .is_some_and(|v| v == "1" || v == "true");
            serve_file_with_range(
                stream,
                head,
                cors_origin,
                &output_path,
                &output_name,
                download,
            );
        }
        ("GET", Some("trace")) => {
            let path = entry.0.lock().unwrap().trace_path.clone();
            serve_file_with_range(stream, head, cors_origin, &path, "trace.json", false);
        }
        ("GET", Some("diag-dot")) => {
            let path = entry.0.lock().unwrap().diag_dot_path.clone();
            serve_file_with_range(stream, head, cors_origin, &path, "diag.dot", false);
        }
        _ => {
            let _ = send_json_response(
                stream,
                404,
                "Not Found",
                cors_origin,
                &json!({ "ok": false, "error": "unsupported job endpoint" }),
            );
        }
    }
}

fn stream_job_sse(
    stream: &mut TcpStream,
    cors_origin: Option<&str>,
    entry: &Arc<(Mutex<JobRecord>, Condvar)>,
    shutdown: &AtomicBool,
) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut header = String::from(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream; charset=utf-8\r\n\
         Cache-Control: no-cache\r\n\
         Connection: close\r\n\
         X-Accel-Buffering: no\r\n",
    );
    append_cors_headers(&mut header, cors_origin, false);
    header.push_str("\r\n");
    if stream.write_all(header.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }

    let mut cursor = 0usize;
    loop {
        let (pending, terminal) = {
            let mut guard = entry.0.lock().unwrap();
            while cursor >= guard.events.len()
                && !guard.status.is_terminal()
                && !shutdown.load(Ordering::SeqCst)
            {
                let (next_guard, timeout) = entry
                    .1
                    .wait_timeout(guard, Duration::from_secs(12))
                    .unwrap();
                guard = next_guard;
                if timeout.timed_out() && cursor >= guard.events.len() {
                    break;
                }
            }
            let slice = if cursor < guard.events.len() {
                guard.events[cursor..].to_vec()
            } else {
                Vec::new()
            };
            cursor = guard.events.len();
            (slice, guard.status.is_terminal())
        };

        if pending.is_empty() {
            if terminal || shutdown.load(Ordering::SeqCst) {
                break;
            }
            if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                break;
            }
            continue;
        }

        for ev in pending {
            let msg = format!("id: {}\nevent: {}\ndata: {}\n\n", ev.id, ev.event, ev.data);
            if stream.write_all(msg.as_bytes()).is_err() {
                return;
            }
        }
        if stream.flush().is_err() {
            return;
        }
        if terminal {
            break;
        }
    }
}

fn serve_file_with_range(
    stream: &mut TcpStream,
    head: &HttpRequestHead,
    cors_origin: Option<&str>,
    path: &Path,
    filename: &str,
    download: bool,
) {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(_) => {
            let _ = send_json_response(
                stream,
                404,
                "Not Found",
                cors_origin,
                &json!({ "ok": false, "error": "artifact not available yet" }),
            );
            return;
        }
    };

    let total_len = match file.metadata() {
        Ok(m) => m.len(),
        Err(error) => {
            let _ = send_json_response(
                stream,
                500,
                "Internal Server Error",
                cors_origin,
                &json!({ "ok": false, "error": error.to_string() }),
            );
            return;
        }
    };

    let content_type = guess_content_type(filename);
    let range = head
        .headers
        .get("range")
        .and_then(|r| parse_byte_range(r, total_len));

    let (status_line, start, length, content_range) = match (head.headers.get("range"), range) {
        (Some(_), None) => {
            let mut resp = format!(
                "HTTP/1.1 416 Range Not Satisfiable\r\n\
                 Content-Range: bytes */{total_len}\r\n\
                 Content-Length: 0\r\n\
                 Connection: close\r\n"
            );
            append_cors_headers(&mut resp, cors_origin, false);
            resp.push_str("\r\n");
            let _ = stream.write_all(resp.as_bytes());
            return;
        }
        (Some(_), Some((s, e))) => (
            "HTTP/1.1 206 Partial Content",
            s,
            e - s + 1,
            Some(format!("bytes {s}-{e}/{total_len}")),
        ),
        (None, _) => ("HTTP/1.1 200 OK", 0, total_len, None),
    };

    if start > 0 && file.seek(SeekFrom::Start(start)).is_err() {
        return;
    }

    let mut resp = format!(
        "{status_line}\r\n\
         Content-Type: {content_type}\r\n\
         Accept-Ranges: bytes\r\n\
         Content-Length: {length}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n"
    );
    if let Some(cr) = content_range {
        resp.push_str(&format!("Content-Range: {cr}\r\n"));
    }
    if download {
        resp.push_str(&format!(
            "Content-Disposition: attachment; filename=\"{filename}\"\r\n"
        ));
    }
    append_cors_headers(&mut resp, cors_origin, false);
    resp.push_str("\r\n");

    if stream.write_all(resp.as_bytes()).is_err() {
        return;
    }

    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));
    let mut limited = file.take(length);
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        match limited.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if stream.write_all(&buf[..n]).is_err() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let _ = stream.flush();
}

fn read_bounded_body(
    stream: &mut TcpStream,
    head: &HttpRequestHead,
    max_bytes: usize,
) -> std::result::Result<Vec<u8>, (u16, String)> {
    if head.content_length as usize > max_bytes {
        return Err((413, format!("request body exceeds {max_bytes} bytes")));
    }
    let target = head.content_length as usize;
    let mut out = Vec::with_capacity(target);
    let take_leftover = head.leftover.len().min(target);
    out.extend_from_slice(&head.leftover[..take_leftover]);
    while out.len() < target {
        let mut buf = [0u8; 8192];
        let want = (target - out.len()).min(buf.len());
        match stream.read(&mut buf[..want]) {
            Ok(0) => return Err((400, "unexpected EOF while reading request body".into())),
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(error) => return Err((400, format!("failed reading request body: {error}"))),
        }
    }
    Ok(out)
}

fn stream_body_to_writer<W: Write>(
    stream: &mut TcpStream,
    head: &HttpRequestHead,
    writer: &mut W,
) -> io::Result<u64> {
    let mut remaining = head.content_length;
    let mut written = 0u64;

    if !head.leftover.is_empty() && remaining > 0 {
        let n = (head.leftover.len() as u64).min(remaining) as usize;
        writer.write_all(&head.leftover[..n])?;
        remaining -= n as u64;
        written += n as u64;
    }

    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    while remaining > 0 {
        let want = (remaining as usize).min(buf.len());
        let n = stream.read(&mut buf[..want])?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "client closed connection before upload completed",
            ));
        }
        writer.write_all(&buf[..n])?;
        remaining -= n as u64;
        written += n as u64;
    }
    Ok(written)
}

fn send_preflight_response(stream: &mut TcpStream, cors_origin: Option<&str>) -> io::Result<()> {
    let mut resp = String::from(
        "HTTP/1.1 204 No Content\r\n\
         Content-Length: 0\r\n\
         Connection: close\r\n",
    );
    append_cors_headers(&mut resp, cors_origin, true);
    resp.push_str("\r\n");
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn send_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    cors_origin: Option<&str>,
    body: &Value,
) -> io::Result<()> {
    let payload = body.to_string();
    let mut resp = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n",
        payload.len()
    );
    append_cors_headers(&mut resp, cors_origin, false);
    resp.push_str("\r\n");
    stream.write_all(resp.as_bytes())?;
    stream.write_all(payload.as_bytes())?;
    stream.flush()
}

fn append_cors_headers(buf: &mut String, cors_origin: Option<&str>, is_preflight: bool) {
    if let Some(origin) = cors_origin {
        buf.push_str(&format!("Access-Control-Allow-Origin: {origin}\r\n"));
        buf.push_str("Vary: Origin\r\n");
        buf.push_str("Access-Control-Expose-Headers: Content-Length, Content-Range, Accept-Ranges, Content-Disposition\r\n");
        if is_preflight {
            buf.push_str("Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n");
            buf.push_str("Access-Control-Allow-Headers: Authorization, Content-Type, X-LMFlow-Token, X-File-Name, Range\r\n");
            buf.push_str("Access-Control-Allow-Private-Network: true\r\n");
            buf.push_str("Access-Control-Max-Age: 600\r\n");
        }
    }
}

fn is_origin_allowed(origin: &str, extra_allowed: &[String]) -> bool {
    let normalized = origin.trim_end_matches('/');
    if extra_allowed
        .iter()
        .any(|o| o == "*" || o.eq_ignore_ascii_case(normalized))
    {
        return true;
    }
    if normalized.eq_ignore_ascii_case("https://lmflow-ai.github.io") {
        return true;
    }
    is_loopback_origin(normalized)
}

fn is_loopback_origin(origin: &str) -> bool {
    let rest = if let Some(r) = origin.strip_prefix("http://") {
        r
    } else if let Some(r) = origin.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    if rest.contains('/') {
        return false;
    }
    let host = if let Some(bracketed) = rest.strip_prefix('[') {
        match bracketed.split_once(']') {
            Some((h, tail)) if tail.is_empty() || tail.starts_with(':') => h,
            _ => return false,
        }
    } else {
        rest.split(':').next().unwrap_or("")
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

fn is_authorized(head: &HttpRequestHead, expected: Option<&str>) -> bool {
    let Some(secret) = expected else {
        return true;
    };
    if let Some(auth) = head.headers.get("authorization") {
        if let Some(bearer) = auth
            .strip_prefix("Bearer ")
            .or_else(|| auth.strip_prefix("bearer "))
        {
            if constant_time_eq(bearer.trim().as_bytes(), secret.as_bytes()) {
                return true;
            }
        }
    }
    if let Some(tok) = head.headers.get("x-lmflow-token") {
        if constant_time_eq(tok.trim().as_bytes(), secret.as_bytes()) {
            return true;
        }
    }
    if let Some(tok) = head.query.get("token") {
        if constant_time_eq(tok.as_bytes(), secret.as_bytes()) {
            return true;
        }
    }
    false
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn validate_sandboxed_yaml(yaml: &str) -> std::result::Result<(), String> {
    let (masked, prefix, _) =
        mask_placeholders(yaml).map_err(|e| format!("invalid parameter placeholder: {e}"))?;
    let doc: serde_yaml::Value =
        serde_yaml::from_str(&masked).map_err(|e| format!("invalid YAML: {e}"))?;
    check_yaml_paths(&doc, &prefix)
}

fn check_yaml_paths(
    value: &serde_yaml::Value,
    placeholder_prefix: &str,
) -> std::result::Result<(), String> {
    match value {
        serde_yaml::Value::Mapping(map) => {
            for (k, v) in map {
                if let Some(key) = k.as_str() {
                    if matches!(
                        key,
                        "path" | "include" | "file" | "input_path" | "output_path"
                    ) {
                        if let Some(path_str) = v.as_str() {
                            let is_placeholder = path_str.starts_with("${")
                                || (!placeholder_prefix.is_empty()
                                    && path_str.contains(placeholder_prefix));
                            if !is_placeholder && is_unsafe_sandbox_path(path_str) {
                                return Err(format!(
                                    "sandboxed mode forbids absolute or parent-traversal path `{path_str}` in `{key}` (start lmflow studio with --allow-host-paths to permit host paths)"
                                ));
                            }
                        }
                    }
                }
                check_yaml_paths(v, placeholder_prefix)?;
            }
        }
        serde_yaml::Value::Sequence(items) => {
            for item in items {
                check_yaml_paths(item, placeholder_prefix)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn is_unsafe_sandbox_path(raw: &str) -> bool {
    let p = Path::new(raw);
    if p.is_absolute() {
        return true;
    }
    p.components().any(|c| {
        matches!(
            c,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    })
}

fn sanitize_filename(raw: &str, fallback: &str) -> String {
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(fallback).trim();
    let cleaned: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let cleaned = cleaned.trim_start_matches('.');
    if cleaned.is_empty() {
        fallback.to_string()
    } else {
        cleaned.chars().take(120).collect()
    }
}

fn is_valid_job_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn json_scalar_to_param(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

fn parse_progress_hint(line: &str) -> Option<f64> {
    if let Some(idx) = line.find("progress=") {
        let rest = &line[idx + "progress=".len()..];
        let num: String = rest
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        if let Ok(v) = num.parse::<f64>() {
            return Some(v.clamp(0.0, 100.0));
        }
    }
    None
}

fn parse_byte_range(header: &str, total: u64) -> Option<(u64, u64)> {
    if total == 0 {
        return None;
    }
    let spec = header.trim().strip_prefix("bytes=")?;
    let first = spec.split(',').next()?.trim();
    let (start_s, end_s) = first.split_once('-')?;
    if start_s.is_empty() {
        let suffix = end_s.parse::<u64>().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = total.saturating_sub(suffix);
        Some((start, total - 1))
    } else {
        let start = start_s.parse::<u64>().ok()?;
        if start >= total {
            return None;
        }
        let end = if end_s.is_empty() {
            total - 1
        } else {
            end_s.parse::<u64>().ok()?.min(total - 1)
        };
        if start > end {
            None
        } else {
            Some((start, end))
        }
    }
}

fn guess_content_type(filename: &str) -> &'static str {
    let ext = filename
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "mp4" | "m4v" => "video/mp4",
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "svg" => "image/svg+xml",
        "json" => "application/json; charset=utf-8",
        "txt" | "log" | "csv" | "yaml" | "yml" | "dot" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn parse_query_string(raw: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in raw.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(pair), String::new()),
        };
        map.insert(k, v);
    }
    map
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn build_paired_studio_url(base_url: &str, endpoint: &str, token: Option<&str>) -> String {
    let base = base_url.split('#').next().unwrap_or(base_url);
    let mut hash = format!("engine={}", percent_encode(endpoint));
    if let Some(tok) = token {
        hash.push_str(&format!("&token={}", percent_encode(tok)));
    }
    format!("{base}#{hash}")
}

fn generate_random_hex(byte_len: usize) -> String {
    let mut bytes = vec![0u8; byte_len];
    let filled = read_os_random(&mut bytes);
    if !filled {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        for chunk in bytes.chunks_mut(8) {
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u128(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
            );
            hasher.write_u32(std::process::id());
            let v = hasher.finish().to_le_bytes();
            for (dst, src) in chunk.iter_mut().zip(v.iter()) {
                *dst = *src;
            }
        }
    }
    let mut out = String::with_capacity(byte_len * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

#[cfg(unix)]
fn read_os_random(buf: &mut [u8]) -> bool {
    File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(buf))
        .is_ok()
}

#[cfg(not(unix))]
fn read_os_random(_buf: &mut [u8]) -> bool {
    false
}

fn probe_command(program: &str, args: &[&str]) -> bool {
    Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn try_open_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let _ = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = Command::new("xdg-open").arg(url).spawn();
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn status_text(code: u16) -> &'static str {
    match code {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        416 => "Range Not Satisfiable",
        422 => "Unprocessable Entity",
        _ => "Internal Server Error",
    }
}
