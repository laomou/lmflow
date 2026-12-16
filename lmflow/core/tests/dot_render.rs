mod common;

use std::io::Write;
use std::process::{Command, Stdio};

use lmflow::config::{GraphConfig, GraphPlan};
use lmflow::{DotView, PollerOptions, PollerOverflow};

fn render_svg(dot: &str) -> Option<String> {
    let available = Command::new("dot").arg("-V").output().is_ok();
    if !available {
        assert!(
            std::env::var_os("LMFLOW_REQUIRE_GRAPHVIZ").is_none(),
            "Graphviz `dot` is required by this test run"
        );
        return None;
    }

    let mut child = Command::new("dot")
        .arg("-Tsvg")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start Graphviz");
    child
        .stdin
        .take()
        .expect("Graphviz stdin")
        .write_all(dot.as_bytes())
        .expect("write DOT");
    let output = child.wait_with_output().expect("wait for Graphviz");
    assert!(
        output.status.success(),
        "Graphviz rejected DOT:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(String::from_utf8(output.stdout).expect("Graphviz SVG is UTF-8"))
}

#[test]
fn graphviz_renders_plain_and_diagnostic_svg() {
    let graph = common::graph_from_yaml(
        r#"
subgraphs:
  pair:
    nodes:
      - { name: pass, kernel: PassThrough, input_ports: [left, right], output_ports: [out] }
    input_ports: [left, right]
    output_ports: [out]
nodes:
  - { name: nested, type: pair, input_ports: [video, metadata], output_ports: [result] }
input_ports: [video, metadata]
output_ports: [result]
"#,
    )
    .unwrap();
    let _poller = graph
        .add_poller_with_options("result", PollerOptions::new(2, PollerOverflow::DropNewest))
        .unwrap();

    let Some(plain_svg) = render_svg(&graph.to_dot()) else {
        return;
    };
    assert!(plain_svg.contains("<svg"));
    assert!(plain_svg.contains("cluster_"));

    let compact_svg =
        render_svg(&graph.to_dot_with_view(DotView::Compact)).expect("Graphviz remains available");
    assert!(compact_svg.contains("<svg"));
    assert!(compact_svg.contains("node state (border)"));
    assert!(compact_svg.contains("CREATED"));
    assert!(!compact_svg.contains("diagnostics"));

    let stats_svg = render_svg(&graph.to_dot_with_stats()).expect("Graphviz remains available");
    assert!(stats_svg.contains("<svg"));
    assert!(stats_svg.contains("diagnostics"));
    assert!(stats_svg.contains("producer currently stalled"));
    assert!(stats_svg.contains("likely missing aligned input"));
    assert!(stats_svg.contains("poller: result"));
    assert!(
        stats_svg.contains("xlink:title") || stats_svg.contains("<title>"),
        "Graphviz SVG should retain hover details"
    );
}

#[test]
fn graphviz_renders_control_characters_in_labels() {
    let graph = common::graph_from_yaml(
        r#"
nodes:
  - name: "node\nname\r\t\u0001"
    kernel: PassThrough
    input_ports: ["in\nport"]
    output_ports: ["out\rport"]
  - { name: sink, kernel: Sink, input_ports: ["out\rport"] }
input_ports: ["in\nport"]
"#,
    )
    .unwrap();

    let dot = graph.to_dot();
    assert!(dot.contains("node\\nname\\r\\\\t\\\\u0001"));
    assert!(dot.contains("in\\nport"));
    assert!(dot.contains("out\\rport"));
    assert!(!dot.contains("node\nname"));
    assert!(!dot.contains('\u{0001}'));

    let Some(svg) = render_svg(&dot) else {
        return;
    };
    assert!(svg.contains("<svg"));
    assert!(svg.contains("node"));
    assert!(svg.contains("name"));
}

#[test]
fn graphviz_escapes_plan_and_runtime_route_labels() {
    let yaml = r#"
nodes:
  - name: "route\"\\\nnode"
    type: route
    input_ports: ["in\"\\\nport"]
    output_ports: ["out\"\\\nport", other]
    mode: first
    unmatched: other
    routes:
      - to: "out\"\\\nport"
        when: { metadata: "meta\"\\\nkey", op: eq, value: x }
input_ports: ["in\"\\\nport"]
output_ports: ["out\"\\\nport", other]
"#;
    let escaped_meta = concat!("meta", "\\\"", "\\\\", "\\n", "key");
    let escaped_node = concat!("route", "\\\"", "\\\\", "\\n", "node");
    let escaped_port = concat!("out", "\\\"", "\\\\", "\\n", "port");
    let double_escaped_meta = escaped_meta.replace('\\', "\\\\").replace('"', "\\\"");
    let double_escaped_port = escaped_port.replace('\\', "\\\\").replace('"', "\\\"");

    let plan_dot = GraphPlan::build(GraphConfig::from_yaml(yaml).unwrap())
        .unwrap()
        .to_dot();
    assert!(plan_dot.contains(escaped_meta), "{plan_dot}");
    assert!(plan_dot.contains(escaped_port), "{plan_dot}");
    assert!(!plan_dot.contains(&double_escaped_meta), "{plan_dot}");
    assert!(!plan_dot.contains("meta\"\\\nkey"), "{plan_dot}");

    let graph = lmflow::Graph::from_yaml(yaml).unwrap();
    let runtime_dot = graph.to_dot_with_view(DotView::Diagnostics);
    assert!(runtime_dot.contains(escaped_meta), "{runtime_dot}");
    assert!(runtime_dot.contains(escaped_node), "{runtime_dot}");
    assert!(runtime_dot.contains(escaped_port), "{runtime_dot}");
    assert!(runtime_dot.contains("\\ntop ports "), "{runtime_dot}");
    assert!(!runtime_dot.contains("\\\\ntop ports "), "{runtime_dot}");
    assert!(!runtime_dot.contains(&double_escaped_meta), "{runtime_dot}");
    assert!(!runtime_dot.contains(&double_escaped_port), "{runtime_dot}");
    assert!(!runtime_dot.contains("meta\"\\\nkey"), "{runtime_dot}");

    if render_svg(&plan_dot).is_none() {
        return;
    }
    render_svg(&runtime_dot).expect("Graphviz remains available");
}
