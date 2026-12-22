use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::Value;

fn lmflow_bin() -> &'static str {
    env!("CARGO_BIN_EXE_lmflow")
}

fn temp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "lmflow_ui_cli_{tag}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn http_request(addr: &str, method: &str, path: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).expect("connect to --ui server");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    let req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).expect("write request");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).expect("read response");
    let text = String::from_utf8(buf).expect("UTF-8 HTTP response");
    let (headers, body) = text
        .split_once("\r\n\r\n")
        .expect("HTTP response separator");
    let status_line = headers.lines().next().expect("HTTP status line");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("numeric status code");
    (status_code, headers.to_string(), body.to_string())
}

#[test]
fn run_ui_serves_live_inspector_snapshot_trace_metrics_and_enforces_read_only() {
    let dir = temp_dir("live");
    let input_path = dir.join("in.txt");
    let output_path = dir.join("out.txt");
    let special_output_path = dir.join("special.txt");
    let graph_path = dir.join("pipeline.yaml");

    // 18 lines at 8 Hz -> ~2.25s run window so the test deterministically queries live HTTP endpoints.
    let lines: String = (1..=18).map(|i| format!("{i}\n")).collect();
    fs::write(&input_path, lines).expect("write input");

    let yaml = format!(
        r#"
nodes:
  - name: src
    kernel: FileSource
    rate: 8
    output_ports: [raw]
    options:
      path: "{}"
  - name: router
    type: route
    input_ports: [raw]
    output_ports: [special_out, normal_out]
    mode: first
    routes:
      - to: special_out
        when: {{ metadata: tag, op: eq, value: special }}
      - to: normal_out
        default: true
  - name: sink
    kernel: FileSink
    input_ports: [normal_out]
    options:
      path: "{}"
  - name: sink_special
    kernel: FileSink
    input_ports: [special_out]
    options:
      path: "{}"
"#,
        input_path.display().to_string().replace('\\', "/"),
        output_path.display().to_string().replace('\\', "/"),
        special_output_path.display().to_string().replace('\\', "/"),
    );
    fs::write(&graph_path, yaml).expect("write graph");

    let mut child = Command::new(lmflow_bin())
        .args([
            "run",
            graph_path.to_str().unwrap(),
            "--ui",
            "127.0.0.1:0",
            "--json",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn lmflow run --ui");

    let stderr = child.stderr.take().expect("stderr pipe");
    let mut stderr_reader = BufReader::new(stderr);
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut ui_addr: Option<String> = None;
    let mut line = String::new();
    while Instant::now() < deadline {
        line.clear();
        let n = stderr_reader
            .read_line(&mut line)
            .expect("read stderr line");
        if n == 0 {
            break;
        }
        if let Some(rest) = line.strip_prefix("ui: listening on http://") {
            if let Some(addr) = rest.split('/').next() {
                ui_addr = Some(addr.to_string());
                break;
            }
        }
    }
    let addr = ui_addr.expect("lmflow --ui should announce listening URL on stderr");

    // 1. GET / -> embedded zero-CDN HTML/SVG inspector
    let (status, headers, body) = http_request(&addr, "GET", "/");
    assert_eq!(status, 200);
    assert!(headers.to_ascii_lowercase().contains("text/html"));
    assert!(body.contains("LMFlow Live Inspector"));
    assert!(!body.contains("https://"));
    assert!(!body.contains("http://"));

    // 2. GET /api/snapshot -> schema_version=1, read_only=true, nodes, edges, route rules, executors
    let (status, _, body) = http_request(&addr, "GET", "/api/snapshot");
    assert_eq!(status, 200);
    let snap: Value = serde_json::from_str(&body).expect("valid snapshot JSON");
    assert_eq!(snap["schema_version"], 1);
    assert_eq!(snap["read_only"], true);
    assert_eq!(snap["stats_level"], "full");
    assert!(snap["trace_capacity"].as_u64().unwrap_or(0) > 0);
    let nodes = snap["nodes"].as_array().expect("nodes array");
    assert_eq!(nodes.len(), 4);
    let router = nodes
        .iter()
        .find(|n| n["name"] == "router")
        .expect("router node");
    assert_eq!(router["route"]["mode"], "first");
    assert_eq!(router["route"]["rules"].as_array().unwrap().len(), 2);
    assert!(!snap["edges"].as_array().unwrap().is_empty());
    assert!(!snap["executors"].as_array().unwrap().is_empty());

    // 3. GET /api/trace -> valid Chrome Trace JSON
    let (status, _, body) = http_request(&addr, "GET", "/api/trace");
    assert_eq!(status, 200);
    let trace: Value = serde_json::from_str(&body).expect("valid chrome trace JSON");
    assert!(trace["traceEvents"].is_array());

    // 4. GET /metrics -> Prometheus exposition
    let (status, headers, body) = http_request(&addr, "GET", "/metrics");
    assert_eq!(status, 200);
    assert!(headers.contains("text/plain; version=0.0.4"));
    assert!(body.contains("lmflow_graph_state "));
    assert!(body.contains("lmflow_node_processed_total{"));
    assert!(body.contains("lmflow_input_queue_packets{"));
    assert!(body.contains("lmflow_edge_dropped_packets_total{"));

    // 5. HEAD supported with empty body
    let (status, _, body) = http_request(&addr, "HEAD", "/api/snapshot");
    assert_eq!(status, 200);
    assert!(body.is_empty());

    // 6. Strictly read-only: mutating HTTP methods return 405 with Allow: GET, HEAD
    for method in ["POST", "PUT", "DELETE", "PATCH"] {
        let (status, headers, _) = http_request(&addr, method, "/api/snapshot");
        assert_eq!(status, 405, "{method} must be rejected as read-only");
        assert!(headers.contains("Allow: GET, HEAD"));
    }

    // 7. Unknown route -> 404
    let (status, _, _) = http_request(&addr, "GET", "/does-not-exist");
    assert_eq!(status, 404);

    // Drain remaining stderr so child never blocks on pipe, then wait for clean completion.
    let mut rest_stderr = String::new();
    let _ = stderr_reader.read_to_string(&mut rest_stderr);
    let output = child.wait_with_output().expect("wait for lmflow run --ui");
    assert!(
        output.status.success(),
        "lmflow run --ui failed: status={:?} stderr={}",
        output.status,
        rest_stderr
    );
    let json_out: Value =
        serde_json::from_slice(&output.stdout).expect("stdout must remain clean JSON with --ui");
    assert_eq!(json_out["ok"], true);
    assert_eq!(json_out["nodes"], 4);

    let written = fs::read_to_string(&output_path).expect("read sink output");
    assert_eq!(written.lines().count(), 18);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ui_flag_validation_rejects_misuse_and_bad_bind_address() {
    let dir = temp_dir("invalid");
    let graph_path = dir.join("min.yaml");
    let input_path = dir.join("in.txt");
    let output_path = dir.join("out.txt");
    fs::write(&input_path, "1\n").unwrap();
    fs::write(
        &graph_path,
        format!(
            "nodes:\n  - name: s\n    kernel: FileSource\n    outputs: [x]\n    options: {{path: \"{}\" }}\n  - name: k\n    kernel: FileSink\n    inputs: [x]\n    options: {{path: \"{}\" }}\n",
            input_path.display().to_string().replace('\\', "/"),
            output_path.display().to_string().replace('\\', "/"),
        ),
    )
    .unwrap();

    // --ui rejected on check-config (exit 2)
    let out = Command::new(lmflow_bin())
        .args(["check-config", graph_path.to_str().unwrap(), "--ui"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    // duplicate --ui rejected (exit 2)
    let out = Command::new(lmflow_bin())
        .args([
            "run",
            graph_path.to_str().unwrap(),
            "--ui",
            "--ui=127.0.0.1:0",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    // empty --ui= rejected (exit 2)
    let out = Command::new(lmflow_bin())
        .args(["run", graph_path.to_str().unwrap(), "--ui="])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    // unparseable bind address fails fast (exit 1)
    let out = Command::new(lmflow_bin())
        .args([
            "run",
            graph_path.to_str().unwrap(),
            "--ui=not-a-valid-addr:99999",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));

    let _ = fs::remove_dir_all(&dir);
}
