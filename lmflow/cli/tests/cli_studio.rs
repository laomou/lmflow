use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_lmflow")
}

struct StudioServer {
    child: Child,
    port: u16,
    token: String,
    work_dir: std::path::PathBuf,
}

impl StudioServer {
    fn spawn(token: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let work_dir = std::env::temp_dir().join(format!("lmflow-studio-test-{stamp}"));
        let mut child = Command::new(cli_bin())
            .args([
                "studio",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--token",
                token,
                "--work-dir",
            ])
            .arg(&work_dir)
            .arg("--json")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn lmflow studio");

        let stdout = child.stdout.take().expect("missing stdout");
        let mut reader = BufReader::new(stdout);
        let mut first_line = String::new();
        reader
            .read_line(&mut first_line)
            .expect("failed to read startup JSON line");
        let info: Value = serde_json::from_str(first_line.trim())
            .unwrap_or_else(|e| panic!("invalid startup JSON `{first_line}`: {e}"));
        assert_eq!(info["ok"], true);
        let port = info["port"].as_u64().expect("missing port") as u16;
        assert!(port > 0);

        Self {
            child,
            port,
            token: token.to_string(),
            work_dir,
        }
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> (u16, String, Vec<u8>) {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("connect failed");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n",
            self.port
        );
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if !body.is_empty() {
            req.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).unwrap();
        if !body.is_empty() {
            stream.write_all(body).unwrap();
        }
        stream.flush().unwrap();

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("missing HTTP header separator");
        let head = String::from_utf8_lossy(&raw[..split]).into_owned();
        let body_bytes = raw[split + 4..].to_vec();
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .expect("missing HTTP status");
        (status, head, body_bytes)
    }
}

impl Drop for StudioServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.work_dir);
    }
}

#[test]
fn studio_help_and_cors_auth_guardrails() {
    let out = Command::new(cli_bin())
        .args(["studio", "--help"])
        .output()
        .expect("run studio --help");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("lmflow studio"));

    let server = StudioServer::spawn("secret-token-xyz");

    // Public health probe works without token
    let (status, headers, body) = server.request(
        "GET",
        "/v1/health",
        &[("Origin", "https://lmflow-ai.github.io")],
        &[],
    );
    assert_eq!(status, 200);
    assert!(headers.contains("Access-Control-Allow-Origin: https://lmflow-ai.github.io"));
    let health: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(health["ok"], true);
    assert_eq!(health["auth_required"], true);

    // Preflight includes Chrome PNA header
    let (status, headers, _) = server.request(
        "OPTIONS",
        "/v1/capabilities",
        &[
            ("Origin", "https://lmflow-ai.github.io"),
            ("Access-Control-Request-Private-Network", "true"),
        ],
        &[],
    );
    assert_eq!(status, 204);
    assert!(headers.contains("Access-Control-Allow-Private-Network: true"));

    // Disallowed origin rejected
    let (status, _, _) = server.request(
        "GET",
        "/v1/health",
        &[("Origin", "https://evil.example")],
        &[],
    );
    assert_eq!(status, 403);

    // Protected route rejects missing/wrong token
    let (status, _, _) = server.request("GET", "/v1/capabilities", &[], &[]);
    assert_eq!(status, 401);

    let auth = format!("Bearer {}", server.token);
    let (status, _, body) = server.request(
        "GET",
        "/v1/capabilities",
        &[("Authorization", auth.as_str())],
        &[],
    );
    assert_eq!(status, 200);
    let caps: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(caps["ok"], true);
    let names: Vec<&str> = caps["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|k| k["name"].as_str())
        .collect();
    assert!(names.contains(&"FileSource"));
    assert!(names.contains(&"FileSink"));
}

#[test]
fn studio_sandbox_upload_job_sse_and_range_output() {
    let server = StudioServer::spawn("run-token-42");
    let auth = format!("Bearer {}", server.token);

    // Reject unsafe host path in sandboxed mode
    let unsafe_job = json!({
        "pipeline": "evil",
        "yaml": "nodes:\n  - name: src\n    kernel: FileSource\n    output_ports: [v]\n    options:\n      path: /etc/passwd\n",
    })
    .to_string();
    let (status, _, _) = server.request(
        "POST",
        "/v1/jobs",
        &[
            ("Authorization", auth.as_str()),
            ("Content-Type", "application/json"),
        ],
        unsafe_job.as_bytes(),
    );
    assert_eq!(status, 400);

    // Upload input file
    let sample_input = b"11\n22\n33\n";
    let (status, _, body) = server.request(
        "POST",
        "/v1/uploads",
        &[
            ("Authorization", auth.as_str()),
            ("X-File-Name", "numbers.txt"),
            ("Content-Type", "text/plain"),
        ],
        sample_input,
    );
    assert_eq!(status, 201);
    let uploaded: Value = serde_json::from_slice(&body).unwrap();
    let upload_id = uploaded["upload_id"].as_str().unwrap().to_string();
    assert_eq!(uploaded["bytes"], sample_input.len());

    // Submit real FileSource -> FileSink graph job
    let graph_yaml = [
        "stats: full",
        "nodes:",
        "  - name: src",
        "    kernel: FileSource",
        "    output_ports: [values]",
        "    options:",
        "      path: ${input}",
        "  - name: sink",
        "    kernel: FileSink",
        "    input_ports: [values]",
        "    options:",
        "      path: ${output}",
    ]
    .join("\n");

    // Validate graph via /v1/check-config
    let check_req = json!({
        "yaml": graph_yaml,
        "params": { "input": "numbers.txt", "output": "copied.txt" },
    })
    .to_string();
    let (status, _, body) = server.request(
        "POST",
        "/v1/check-config",
        &[
            ("Authorization", auth.as_str()),
            ("Content-Type", "application/json"),
        ],
        check_req.as_bytes(),
    );
    assert_eq!(status, 200);
    let check_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(check_json["ok"], true);

    let job_req = json!({
        "pipeline": "test-copy",
        "upload_id": upload_id,
        "output_name": "copied.txt",
        "yaml": graph_yaml,
    })
    .to_string();

    let (status, _, body) = server.request(
        "POST",
        "/v1/jobs",
        &[
            ("Authorization", auth.as_str()),
            ("Content-Type", "application/json"),
        ],
        job_req.as_bytes(),
    );
    assert_eq!(status, 202);
    let created: Value = serde_json::from_slice(&body).unwrap();
    let job_id = created["job_id"].as_str().unwrap().to_string();

    // Stream SSE until terminal event closes connection
    let sse_path = format!("/v1/jobs/{job_id}/events?token={}", server.token);
    let (status, headers, sse_body) = server.request("GET", &sse_path, &[], &[]);
    assert_eq!(status, 200);
    assert!(headers.contains("text/event-stream"));
    let sse_text = String::from_utf8_lossy(&sse_body);
    assert!(
        sse_text.contains("event: done"),
        "unexpected SSE:\n{sse_text}"
    );

    // Full output fetch
    let output_path = format!("/v1/jobs/{job_id}/output");
    let (status, _, out_bytes) = server.request(
        "GET",
        &output_path,
        &[("Authorization", auth.as_str())],
        &[],
    );
    assert_eq!(status, 200);
    assert_eq!(out_bytes, sample_input);

    // Byte-range fetch (used by browser <video> seeking)
    let (status, headers, partial_bytes) = server.request(
        "GET",
        &output_path,
        &[("Authorization", auth.as_str()), ("Range", "bytes=0-2")],
        &[],
    );
    assert_eq!(status, 206);
    assert!(headers.contains("Content-Range: bytes 0-2/9"));
    assert_eq!(partial_bytes, b"11\n");

    // Trace and diag-dot artifacts exist
    let (status, _, trace_bytes) = server.request(
        "GET",
        &format!("/v1/jobs/{job_id}/trace"),
        &[("Authorization", auth.as_str())],
        &[],
    );
    assert_eq!(status, 200);
    assert!(!trace_bytes.is_empty());

    let (status, _, dot_bytes) = server.request(
        "GET",
        &format!("/v1/jobs/{job_id}/diag-dot"),
        &[("Authorization", auth.as_str())],
        &[],
    );
    assert_eq!(status, 200);
    assert!(String::from_utf8_lossy(&dot_bytes).contains("digraph"));
}
