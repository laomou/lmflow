use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_TEMP_DIR: AtomicUsize = AtomicUsize::new(0);

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        let id = NEXT_TEMP_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("lmflow-cli-run-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, name: &str, contents: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, contents).unwrap();
        path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn lmflow() -> Command {
    Command::new(env!("CARGO_BIN_EXE_lmflow"))
}

fn json_stdout(output: &Output) -> serde_json::Value {
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("invalid JSON stdout: {error}\n{output:?}"))
}

#[test]
fn help_and_version_are_available() {
    let help = lmflow().arg("--help").output().unwrap();
    assert!(help.status.success(), "{help:?}");
    let help = String::from_utf8(help.stdout).unwrap();
    assert!(help.contains("check-config"), "{help}");
    assert!(help.contains("run <graph.yaml>"), "{help}");
    assert!(help.contains("kernels [--json] [--contracts]"), "{help}");
    assert!(help.contains("-- <key=value>..."), "{help}");
    assert!(help.contains("${key}"), "{help}");

    let version = lmflow().arg("--version").output().unwrap();
    assert!(version.status.success(), "{version:?}");
    assert_eq!(
        String::from_utf8(version.stdout).unwrap().trim(),
        format!("lmflow {}", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn kernels_json_is_sorted_and_lists_binary_file_kernels() {
    let output = lmflow().args(["kernels", "--json"]).output().unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["schema_version"], 1);
    let kernels = value["kernels"].as_array().unwrap();
    let names: Vec<_> = kernels
        .iter()
        .map(|kernel| kernel["name"].as_str().unwrap())
        .collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(names, sorted);
    assert!(
        names.iter().all(|name| !name.starts_with("__lmflow.")),
        "internal execution primitives must not be listed as user kernels: {names:?}"
    );
    for expected in ["FileSink", "FileSource"] {
        let kernel = kernels
            .iter()
            .find(|kernel| kernel["name"] == expected)
            .unwrap();
        assert_eq!(kernel["language"], "Rust");
        assert!(kernel.get("contract").is_none());
    }
}

#[test]
fn kernels_contracts_json_and_text_report_declared_ports() {
    for args in [
        ["kernels", "--json", "--contracts"],
        ["kernels", "--contracts", "--json"],
    ] {
        let output = lmflow().args(args).output().unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
        let value = json_stdout(&output);
        assert_eq!(value["schema_version"], 1);
        let kernels = value["kernels"].as_array().unwrap();

        let source = kernels.iter().find(|k| k["name"] == "FileSource").unwrap();
        assert_eq!(source["language"], "Rust");
        assert_eq!(source["contract"]["status"], "declared");
        assert_eq!(source["contract"]["inputs"], serde_json::json!([]));
        assert_eq!(
            source["contract"]["outputs"],
            serde_json::json!([{"index": 0, "type": "I64", "type_id": 2, "optional": false, "variadic": false}])
        );
        assert_eq!(source["contract"]["inputs_dynamic"], false);
        assert_eq!(source["contract"]["outputs_dynamic"], false);
        assert_eq!(
            source["contract"]["required_side_packets"],
            serde_json::json!([])
        );

        let sink = kernels.iter().find(|k| k["name"] == "FileSink").unwrap();
        assert_eq!(sink["contract"]["status"], "declared");
        assert_eq!(
            sink["contract"]["inputs"],
            serde_json::json!([{"index": 0, "type": "I64", "type_id": 2, "optional": false, "variadic": false}])
        );
        assert_eq!(sink["contract"]["outputs"], serde_json::json!([]));
    }

    let text_out = lmflow().args(["kernels", "--contracts"]).output().unwrap();
    assert!(text_out.status.success(), "{text_out:?}");
    let stdout = String::from_utf8(text_out.stdout).unwrap();
    assert!(
        stdout.contains("FileSource") && stdout.contains("out=[0:I64]"),
        "{stdout}"
    );
    assert!(
        stdout.contains("FileSink") && stdout.contains("in=[0:I64]"),
        "{stdout}"
    );

    for bad_args in [
        vec!["kernels", "--unknown"],
        vec!["kernels", "--json", "--json"],
        vec!["kernels", "--contracts", "--contracts"],
    ] {
        let bad = lmflow().args(&bad_args).output().unwrap();
        assert_eq!(bad.status.code(), Some(2), "{bad_args:?} -> {bad:?}");
    }
}

#[test]
fn run_executes_file_pipeline_with_paths_relative_to_task() {
    let dir = TestDir::new();
    dir.write("input.txt", "1\n\n2\n3\n");
    let task = dir.write(
        "task.yaml",
        r#"
nodes:
  - name: source
    kernel: FileSource
    output_ports: [out]
    options: { path: input.txt }
  - name: sink
    kernel: FileSink
    input_ports: [out]
    options: { path: output.txt }
"#,
    );

    let output = lmflow()
        .arg("run")
        .arg(&task)
        .arg("--json")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["ok"], true);
    assert_eq!(value["nodes"], 2);
    assert_eq!(value["counters"]["FileSource.records"], 3);
    assert_eq!(value["counters"]["FileSink.records"], 3);
    assert_eq!(
        fs::read_to_string(dir.path().join("output.txt")).unwrap(),
        "1\n2\n3\n"
    );
}

#[test]
fn run_substitutes_task_parameters_and_preserves_scalar_types() {
    let dir = TestDir::new();
    dir.write("input data.txt", "1\n2\n3\n");
    let task = dir.write(
        "task.yaml",
        r#"
max_queue_size: ${queue}
nodes:
  - name: source
    kernel: FileSource
    output_ports: [out]
    options: { path: "${input}" }
  - name: sink
    kernel: FileSink
    input_ports: [out]
    options: { path: "output-${name}.txt" }
"#,
    );

    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .args([
            "--json",
            "--",
            "input=input data.txt",
            "queue=7",
            "name=result",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["ok"], true);
    assert_eq!(value["counters"]["FileSource.records"], 3);
    assert_eq!(value["counters"]["FileSink.records"], 3);
    assert_eq!(
        fs::read_to_string(dir.path().join("output-result.txt")).unwrap(),
        "1\n2\n3\n"
    );
}

#[test]
fn run_reports_missing_task_parameter() {
    let dir = TestDir::new();
    let task = dir.write(
        "task.yaml",
        r#"
nodes:
  - name: source
    kernel: FileSource
    output_ports: [out]
    options: { path: "${input}" }
"#,
    );
    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["ok"], false);
    assert!(value["diagnostics"][0]["message"]
        .as_str()
        .unwrap()
        .contains("missing task parameter `input`"));
}

#[test]
fn run_reports_unused_task_parameter() {
    let dir = TestDir::new();
    let task = dir.write("task.yaml", "nodes: []\n");
    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .args(["--json", "--", "unused=1"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["ok"], false);
    assert!(value["diagnostics"][0]["message"]
        .as_str()
        .unwrap()
        .contains("unused task parameter(s): unused"));
}

#[test]
fn run_rejects_duplicate_task_parameters() {
    let dir = TestDir::new();
    let task = dir.write("task.yaml", "nodes: []\n");
    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .args(["--", "input=a", "input=b"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(String::from_utf8(output.stderr)
        .unwrap()
        .contains("duplicate task parameter `input`"));
}

#[test]
fn run_rejects_invalid_task_parameter_keys() {
    let dir = TestDir::new();
    let task = dir.write("task.yaml", "nodes: []\n");
    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .args(["--", "1bad=value"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(String::from_utf8(output.stderr)
        .unwrap()
        .contains("invalid task parameter key `1bad`"));
}

#[test]
fn run_substitutes_parameters_in_included_subgraphs() {
    let dir = TestDir::new();
    dir.write("input.txt", "4\n5\n");
    dir.write(
        "subgraphs.yaml",
        r#"
subgraphs:
  Read:
    input_ports: []
    output_ports: [out]
    nodes:
      - name: source
        kernel: FileSource
        output_ports: [out]
        options: { path: "${input}" }
"#,
    );
    let task = dir.write(
        "task.yaml",
        r#"
include: [subgraphs.yaml]
nodes:
  - name: read
    type: Read
    output_ports: [out]
  - name: sink
    kernel: FileSink
    input_ports: [out]
    options: { path: "${output}" }
"#,
    );

    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .args(["--json", "--", "input=input.txt", "output=included.txt"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["ok"], true);
    assert_eq!(value["counters"]["FileSource.records"], 2);
    assert_eq!(value["counters"]["FileSink.records"], 2);
    assert_eq!(
        fs::read_to_string(dir.path().join("included.txt")).unwrap(),
        "4\n5\n"
    );
}

#[test]
fn task_separator_keeps_help_flags_out_of_lmflow_options() {
    let dir = TestDir::new();
    let task = dir.write("task.yaml", "nodes: []\n");
    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .args(["--", "--help"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(String::from_utf8(output.stderr)
        .unwrap()
        .contains("must use key=value"));
}

#[test]
fn run_reports_unknown_kernel_as_machine_readable_failure() {
    let dir = TestDir::new();
    let task = dir.write(
        "task.yaml",
        r#"
nodes:
  - { name: missing, kernel: DoesNotExist, output_ports: [out] }
"#,
    );
    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["ok"], false);
    assert!(value["diagnostics"][0]["message"]
        .as_str()
        .unwrap()
        .contains("not registered"));
    assert!(String::from_utf8(output.stderr)
        .unwrap()
        .contains("not registered"));
}

#[test]
fn run_reports_bad_yaml_as_machine_readable_failure() {
    let dir = TestDir::new();
    let task = dir.write("task.yaml", "nodes: [\n");
    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["ok"], false);
    assert!(!value["diagnostics"][0]["message"]
        .as_str()
        .unwrap()
        .is_empty());
}

#[test]
fn run_reports_runtime_failure_with_node_and_line_context() {
    let dir = TestDir::new();
    dir.write("input.txt", "1\nnot-an-i64\n");
    let task = dir.write(
        "task.yaml",
        r#"
nodes:
  - name: source
    kernel: FileSource
    output_ports: [out]
    options: { path: input.txt }
  - name: sink
    kernel: FileSink
    input_ports: [out]
    options: { path: output.txt }
"#,
    );
    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["ok"], false);
    let message = value["diagnostics"][0]["message"].as_str().unwrap();
    assert!(message.contains("source"), "{message}");
    assert!(message.contains("line 2"), "{message}");
    assert!(message.contains("expected an i64"), "{message}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("source"), "{stderr}");
    assert!(stderr.contains("line 2"), "{stderr}");
}

#[test]
fn run_exports_chrome_trace_and_diagnostic_dot_on_success() {
    let dir = TestDir::new();
    dir.write("input.txt", "10\n20\n30\n");
    let task = dir.write(
        "task.yaml",
        r#"
nodes:
  - name: source
    kernel: FileSource
    output_ports: [out]
    options: { path: input.txt }
  - name: sink
    kernel: FileSink
    input_ports: [out]
    options: { path: output.txt }
"#,
    );
    let trace_path = dir.path().join("trace.json");
    let diag_dot_path = dir.path().join("diag.dot");

    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .arg("--trace")
        .arg(&trace_path)
        .arg("--diag-dot")
        .arg(&diag_dot_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");

    let value = json_stdout(&output);
    assert_eq!(value["ok"], true);
    assert_eq!(
        value["artifacts"]["trace"],
        trace_path.to_string_lossy().as_ref()
    );
    assert_eq!(
        value["artifacts"]["diag_dot"],
        diag_dot_path.to_string_lossy().as_ref()
    );
    assert_eq!(value["summary"]["stats_level"], "full");
    assert_eq!(value["summary"]["trace_capacity"], 65_536);
    assert_eq!(value["summary"]["error_total"], 0);
    assert!(value["summary"]["processed_total"].as_u64().unwrap() >= 6);
    assert!(value["summary"]["slowest_node"]["name"].is_string());
    assert_eq!(value["summary"]["node_stats"].as_array().unwrap().len(), 2);

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let trace: serde_json::Value = serde_json::from_str(&trace_text).unwrap();
    let events = trace["traceEvents"].as_array().unwrap();
    assert!(
        !events.is_empty(),
        "expected non-empty traceEvents: {trace_text}"
    );
    assert!(
        events.iter().any(|event| event["cat"] == "process"),
        "expected process spans in trace: {trace_text}"
    );
    assert!(
        events.iter().any(|event| event["cat"] == "shutdown"),
        "expected shutdown spans in trace: {trace_text}"
    );

    let dot_text = fs::read_to_string(&diag_dot_path).unwrap();
    assert!(dot_text.contains("digraph"), "{dot_text}");
    assert!(dot_text.contains("source"), "{dot_text}");
    assert!(dot_text.contains("sink"), "{dot_text}");
    assert!(dot_text.contains("FileSource"), "{dot_text}");
    assert!(dot_text.contains("FileSink"), "{dot_text}");
}

#[test]
fn run_trace_respects_configured_trace_capacity_and_equals_syntax() {
    let dir = TestDir::new();
    dir.write("input.txt", "1\n2\n3\n4\n5\n");
    let task = dir.write(
        "task.yaml",
        r#"
trace_capacity: 4
nodes:
  - name: source
    kernel: FileSource
    output_ports: [out]
    options: { path: input.txt }
  - name: sink
    kernel: FileSink
    input_ports: [out]
    options: { path: output.txt }
"#,
    );
    let trace_path = dir.path().join("bounded.json");

    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .arg(format!("--trace={}", trace_path.display()))
        .arg("--json")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");

    let value = json_stdout(&output);
    assert_eq!(value["ok"], true);
    assert_eq!(value["summary"]["trace_capacity"], 4);
    assert_eq!(value["artifacts"]["diag_dot"], serde_json::Value::Null);

    let trace: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&trace_path).unwrap()).unwrap();
    let events = trace["traceEvents"].as_array().unwrap();
    let complete_events: Vec<_> = events.iter().filter(|event| event["ph"] == "X").collect();
    assert!(!complete_events.is_empty());
    assert!(
        complete_events.len() <= 4,
        "configured trace_capacity=4 should cap recorded spans, got {}",
        complete_events.len()
    );
}

#[test]
fn run_exports_trace_and_diag_dot_on_controlled_runtime_and_start_failures() {
    // 1. Mid-run process failure
    let dir = TestDir::new();
    dir.write("input.txt", "1\nnot-an-i64\n");
    let task = dir.write(
        "task.yaml",
        r#"
nodes:
  - name: source
    kernel: FileSource
    output_ports: [out]
    options: { path: input.txt }
  - name: sink
    kernel: FileSink
    input_ports: [out]
    options: { path: output.txt }
"#,
    );
    let trace_path = dir.path().join("fail-trace.json");
    let diag_dot_path = dir.path().join("fail-diag.dot");

    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .arg("--trace")
        .arg(&trace_path)
        .arg("--diag-dot")
        .arg(&diag_dot_path)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");

    let value = json_stdout(&output);
    assert_eq!(value["ok"], false);
    assert_eq!(
        value["artifacts"]["trace"],
        trace_path.to_string_lossy().as_ref()
    );
    assert_eq!(
        value["artifacts"]["diag_dot"],
        diag_dot_path.to_string_lossy().as_ref()
    );
    assert!(value["summary"]["error_total"].as_u64().unwrap() >= 1);

    let trace: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&trace_path).unwrap()).unwrap();
    assert!(!trace["traceEvents"].as_array().unwrap().is_empty());
    let dot_text = fs::read_to_string(&diag_dot_path).unwrap();
    assert!(dot_text.contains("digraph"), "{dot_text}");
    assert!(dot_text.contains("source"), "{dot_text}");

    // 2. Startup (begin_run) failure: missing input file
    let start_fail_task = dir.write(
        "start_fail.yaml",
        r#"
nodes:
  - name: source
    kernel: FileSource
    output_ports: [out]
    options: { path: does-not-exist.txt }
  - name: sink
    kernel: FileSink
    input_ports: [out]
    options: { path: output2.txt }
"#,
    );
    let start_trace = dir.path().join("start-fail-trace.json");
    let start_dot = dir.path().join("start-fail-diag.dot");
    let output = lmflow()
        .args(["run"])
        .arg(&start_fail_task)
        .arg(format!("--trace={}", start_trace.display()))
        .arg(format!("--diag-dot={}", start_dot.display()))
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["ok"], false);
    assert_eq!(
        value["artifacts"]["trace"],
        start_trace.to_string_lossy().as_ref()
    );
    assert_eq!(
        value["artifacts"]["diag_dot"],
        start_dot.to_string_lossy().as_ref()
    );
    let trace: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&start_trace).unwrap()).unwrap();
    assert!(!trace["traceEvents"].as_array().unwrap().is_empty());
    let dot_text = fs::read_to_string(&start_dot).unwrap();
    assert!(dot_text.contains("digraph"), "{dot_text}");
}

#[test]
fn run_rejects_invalid_trace_and_diag_dot_option_usage() {
    let dir = TestDir::new();
    let task = dir.write("task.yaml", "nodes: []\n");

    let cases: &[&[&str]] = &[
        &["check-config", "--trace", "a.json"],
        &["check-config", "--diag-dot", "a.dot"],
        &["run", "--trace"],
        &["run", "--diag-dot"],
        &["run", "--trace", "--json"],
        &["run", "--trace="],
        &["run", "--diag-dot="],
        &["run", "--trace", "a.json", "--trace", "b.json"],
        &["run", "--diag-dot", "a.dot", "--diag-dot", "b.dot"],
    ];

    for case in cases {
        let mut cmd = lmflow();
        cmd.arg(case[0]).arg(&task).args(&case[1..]);
        let output = cmd.output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "expected usage error for {case:?}, got {output:?}"
        );
    }
}

#[test]
fn run_reports_artifact_write_failure_cleanly() {
    let dir = TestDir::new();
    dir.write("input.txt", "1\n");
    let task = dir.write(
        "task.yaml",
        r#"
nodes:
  - name: source
    kernel: FileSource
    output_ports: [out]
    options: { path: input.txt }
  - name: sink
    kernel: FileSink
    input_ports: [out]
    options: { path: output.txt }
"#,
    );
    let bad_trace = dir.path().join("missing-parent-dir").join("trace.json");
    let good_dot = dir.path().join("diag.dot");
    let output = lmflow()
        .args(["run"])
        .arg(&task)
        .arg("--trace")
        .arg(&bad_trace)
        .arg("--diag-dot")
        .arg(&good_dot)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["ok"], false);
    assert_eq!(value["artifacts"]["trace"], serde_json::Value::Null);
    assert_eq!(
        value["artifacts"]["diag_dot"],
        good_dot.to_string_lossy().as_ref()
    );
    assert!(value["diagnostics"][0]["message"]
        .as_str()
        .unwrap()
        .contains("cannot write trace"));
    assert!(
        good_dot.exists(),
        "independent artifact should still be written"
    );
}

#[test]
fn run_diag_dot_respects_explicit_stats_and_prints_text_artifact_paths() {
    let dir = TestDir::new();
    dir.write("input.txt", "7\n8\n");
    let explicit_basic = dir.write(
        "basic.yaml",
        r#"
stats: basic
nodes:
  - name: source
    kernel: FileSource
    output_ports: [out]
    options: { path: input.txt }
  - name: sink
    kernel: FileSink
    input_ports: [out]
    options: { path: output_basic.txt }
"#,
    );
    let dot_basic = dir.path().join("basic.dot");
    let output = lmflow()
        .args(["run"])
        .arg(&explicit_basic)
        .arg("--diag-dot")
        .arg(&dot_basic)
        .arg("--json")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let value = json_stdout(&output);
    assert_eq!(value["summary"]["stats_level"], "basic");
    assert_eq!(value["summary"]["trace_capacity"], 0);
    assert!(fs::read_to_string(&dot_basic).unwrap().contains("digraph"));

    let dot_text = dir.path().join("text.dot");
    let trace_text = dir.path().join("text.trace.json");
    let text_out = lmflow()
        .args(["run"])
        .arg(&explicit_basic)
        .arg("--trace")
        .arg(&trace_text)
        .arg("--diag-dot")
        .arg(&dot_text)
        .output()
        .unwrap();
    assert!(text_out.status.success(), "{text_out:?}");
    let stdout = String::from_utf8(text_out.stdout).unwrap();
    assert!(
        stdout.contains(&format!("trace: {}", trace_text.display())),
        "{stdout}"
    );
    assert!(
        stdout.contains(&format!("diag-dot: {}", dot_text.display())),
        "{stdout}"
    );
}
