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

fn http_request_ex(
    addr: &str,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: &str,
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).expect("connect to --ui server");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if !body.is_empty() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        ));
    }
    req.push_str("\r\n");
    req.push_str(body);
    stream.write_all(req.as_bytes()).expect("write request");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).expect("read response");
    let text = String::from_utf8(buf).expect("UTF-8 HTTP response");
    let (headers, resp_body) = text
        .split_once("\r\n\r\n")
        .expect("HTTP response separator");
    let status_line = headers.lines().next().expect("HTTP status line");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("numeric status code");
    (status_code, headers.to_string(), resp_body.to_string())
}

fn http_request(addr: &str, method: &str, path: &str) -> (u16, String, String) {
    http_request_ex(addr, method, path, &[], "")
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
    //    and control endpoints return 403 / 405 when --ui-control is not enabled.
    for method in ["POST", "PUT", "DELETE", "PATCH"] {
        let (status, headers, _) = http_request(&addr, method, "/api/snapshot");
        assert_eq!(status, 405, "{method} must be rejected as read-only");
        assert!(headers.contains("Allow: GET, HEAD"));
    }
    let (status, _, _) = http_request(&addr, "GET", "/api/nodes/router/options");
    assert_eq!(
        status, 403,
        "control GET must be rejected without --ui-control"
    );
    let (status, _, _) = http_request_ex(
        &addr,
        "POST",
        "/api/nodes/router/options",
        &[],
        r#"{"options":{}}"#,
    );
    assert_eq!(
        status, 405,
        "control POST must be rejected without --ui-control"
    );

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
            "nodes:\n  - name: s\n    kernel: FileSource\n    output_ports: [x]\n    options: {{path: \"{}\" }}\n  - name: k\n    kernel: FileSink\n    input_ports: [x]\n    options: {{path: \"{}\" }}\n",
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

    // --ui-control rejected on check-config (exit 2)
    let out = Command::new(lmflow_bin())
        .args(["check-config", graph_path.to_str().unwrap(), "--ui-control"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    // --ui-control-token without --ui-control rejected (exit 2)
    let out = Command::new(lmflow_bin())
        .args([
            "run",
            graph_path.to_str().unwrap(),
            "--ui",
            "127.0.0.1:0",
            "--ui-control-token",
            "secret",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    // non-loopback --ui-control without token fails fast (exit 1)
    let out = Command::new(lmflow_bin())
        .env_remove("LMFLOW_UI_CONTROL_TOKEN")
        .args([
            "run",
            graph_path.to_str().unwrap(),
            "--ui",
            "0.0.0.0:0",
            "--ui-control",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--ui-control-token") || stderr.contains("LMFLOW_UI_CONTROL_TOKEN"),
        "expected token requirement error, got: {stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn run_ui_control_updates_routes_enforces_auth_and_reports_rollback_end_to_end() {
    let dir = temp_dir("control_live");
    let input_path = dir.join("in.txt");
    let normal_path = dir.join("normal.txt");
    let special_path = dir.join("special.txt");
    let graph_path = dir.join("pipeline.yaml");

    // 28 lines at 8 Hz (~3.5s window) so mid-run live control updates execute deterministically.
    let lines: String = (1..=28).map(|i| format!("{i}\n")).collect();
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
  - name: sink_normal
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
        normal_path.display().to_string().replace('\\', "/"),
        special_path.display().to_string().replace('\\', "/"),
    );
    fs::write(&graph_path, yaml).expect("write graph");

    let mut child = Command::new(lmflow_bin())
        .env("LMFLOW_UI_CONTROL_TOKEN", "env-secret-token")
        .args([
            "run",
            graph_path.to_str().unwrap(),
            "--ui",
            "127.0.0.1:0",
            "--ui-control",
            "--json",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn lmflow run --ui-control");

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
    let addr = ui_addr.expect("lmflow --ui-control should announce listening URL on stderr");

    // 1. Snapshot advertises control_enabled=true and control_auth_required=true.
    let (status, _, body) = http_request(&addr, "GET", "/api/snapshot");
    assert_eq!(status, 200);
    let snap: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(snap["read_only"], false);
    assert_eq!(snap["control_enabled"], true);
    assert_eq!(snap["control_auth_required"], true);

    // 2. Missing Bearer token -> 401; foreign Origin -> 403.
    let (status, _, _) = http_request(&addr, "GET", "/api/nodes/router/options");
    assert_eq!(status, 401);

    let auth = [("Authorization", "Bearer env-secret-token")];
    let (status, _, body) = http_request_ex(&addr, "GET", "/api/nodes/router/options", &auth, "");
    assert_eq!(status, 200);
    let initial: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(initial["version"], 0);
    assert_eq!(initial["is_route"], true);

    let (status, _, _) = http_request_ex(
        &addr,
        "POST",
        "/api/nodes/router/options",
        &[
            ("Authorization", "Bearer env-secret-token"),
            ("Origin", "https://evil.example"),
        ],
        r#"{"options":{"mode":"first","routes":[{"to":"special_out","default":true}]}}"#,
    );
    assert_eq!(status, 403);

    // 3. Hot-update router default branch from normal_out -> special_out mid-run.
    let (status, _, body) = http_request_ex(
        &addr,
        "POST",
        "/api/nodes/router/options",
        &auth,
        r#"{"options":{"mode":"first","routes":[{"to":"special_out","default":true}]},"mode":"replace","wait_ms":1200}"#,
    );
    assert_eq!(status, 200, "route live update failed: {body}");
    let updated: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(updated["ok"], true);
    assert_eq!(updated["status"], "applied");
    assert_eq!(updated["active_version"], 1);

    // 4. Attempting to mutate FileSource path live rolls back cleanly (422) without crashing run.
    let (status, _, body) = http_request_ex(
        &addr,
        "POST",
        "/api/nodes/src/options",
        &auth,
        r#"{"options":{"path":"/tmp/forbidden-live-change.txt"},"mode":"merge_patch","wait_ms":1200}"#,
    );
    assert_eq!(status, 422, "expected 422 rollback, got {status}: {body}");
    let rolled: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(rolled["ok"], false);
    assert_eq!(rolled["status"], "rolled_back");
    assert!(
        rolled["last_rejection_error"]
            .as_str()
            .unwrap_or("")
            .contains("path"),
        "expected FileSource rejection diagnostic, got: {rolled}"
    );

    let mut rest_stderr = String::new();
    let _ = stderr_reader.read_to_string(&mut rest_stderr);
    let output = child
        .wait_with_output()
        .expect("wait for lmflow run --ui-control");
    assert!(
        output.status.success(),
        "lmflow run --ui-control failed: status={:?} stderr={}",
        output.status,
        rest_stderr
    );
    let json_out: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json_out["ok"], true);

    let normal_count = fs::read_to_string(&normal_path)
        .unwrap_or_default()
        .lines()
        .count();
    let special_count = fs::read_to_string(&special_path)
        .unwrap_or_default()
        .lines()
        .count();
    assert_eq!(
        normal_count + special_count,
        28,
        "zero frames must be dropped across live route switch + FileSource rollback (normal={normal_count}, special={special_count})"
    );
    assert!(
        special_count > 0,
        "packets emitted after live route update must flow to special_out (normal={normal_count}, special={special_count})"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn run_ui_keep_open_serves_terminated_snapshot_and_validates_preview_flags() {
    let dir = temp_dir("keep_open");
    let input_path = dir.join("in.txt");
    let output_path = dir.join("out.txt");
    let graph_path = dir.join("pipeline.yaml");

    fs::write(&input_path, "1\n2\n").unwrap();
    let yaml = format!(
        r#"
nodes:
  - name: src
    kernel: FileSource
    output_ports: [raw]
    options:
      path: "{}"
  - name: sink
    kernel: FileSink
    input_ports: [raw]
    options:
      path: "{}"
"#,
        input_path.display().to_string().replace('\\', "/"),
        output_path.display().to_string().replace('\\', "/"),
    );
    fs::write(&graph_path, yaml).unwrap();

    // Mutually exclusive --ui-preview + --no-ui-preview fails with usage exit code 2.
    let bad = Command::new(lmflow_bin())
        .args([
            "run",
            graph_path.to_str().unwrap(),
            "--ui",
            "127.0.0.1:0",
            "--ui-preview",
            "--no-ui-preview",
        ])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));

    // --ui-keep-open + --no-ui-preview keeps serving the terminated snapshot after completion.
    let mut child = Command::new(lmflow_bin())
        .args([
            "run",
            graph_path.to_str().unwrap(),
            "--ui",
            "127.0.0.1:0",
            "--no-ui-preview",
            "--ui-keep-open",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn lmflow run --ui-keep-open");

    let stderr = child.stderr.take().unwrap();
    let mut stderr_reader = BufReader::new(stderr);
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut ui_addr: Option<String> = None;
    let mut kept_open = false;
    let mut line = String::new();
    while Instant::now() < deadline {
        line.clear();
        let n = stderr_reader.read_line(&mut line).unwrap();
        if n == 0 {
            break;
        }
        if let Some(rest) = line.strip_prefix("ui: listening on http://") {
            if let Some(addr) = rest.split('/').next() {
                ui_addr = Some(addr.to_string());
            }
        }
        if line.contains("keeping inspector open at http://") {
            kept_open = true;
            break;
        }
    }
    let addr = ui_addr.expect("expected listening URL on stderr");
    assert!(
        kept_open,
        "expected --ui-keep-open notice on stderr after finite graph finished"
    );

    // Graph has already finished, yet HTTP inspector still serves terminated state!
    let (status, _, body) = http_request(&addr, "GET", "/api/snapshot");
    assert_eq!(status, 200);
    let snap: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(snap["state"], "terminated");
    assert_eq!(snap["preview"]["enabled"], false);
    assert_eq!(snap["preview"]["disabled_reason"], "flag");

    // --no-ui-preview enforces 403 on preview endpoints.
    let (status, _, _) = http_request(&addr, "GET", "/api/preview/anything/frame");
    assert_eq!(status, 403);

    // Stop child cleanly (SIGINT on Unix tests clean exit code 0; kill fallback elsewhere).
    #[cfg(unix)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("kill").args(["-INT", &pid]).status();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "Ctrl-C after completed --ui-keep-open run must exit 0, got {:?}",
            output.status
        );
    }
    #[cfg(not(unix))]
    {
        let _ = child.kill();
        let _ = child.wait();
    }

    let _ = fs::remove_dir_all(&dir);
}
