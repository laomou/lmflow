mod common;

use lmflow::config::{GraphConfig, GraphPlan, NodeConfig};
use lmflow::Error;

#[test]
fn preflight_does_not_require_kernel_registration() {
    let config = GraphConfig::preflight_from_yaml(
        r#"
nodes:
  - { name: pass, kernel: NotLinkedYet, output_ports: [out] }
output_ports: [out]
"#,
    )
    .unwrap();
    assert_eq!(config.nodes.len(), 1);
    assert_eq!(config.nodes[0].kernel, "NotLinkedYet");
}

#[test]
fn preflight_expands_subgraphs_and_clears_include() {
    let config = GraphConfig::preflight_from_yaml(
        r#"
nodes:
  - { name: stage, type: Tiny, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
subgraphs:
  Tiny:
    input_ports: [in]
    output_ports: [out]
    nodes:
      - { name: inner, kernel: NotLinkedYet, input_ports: [in], output_ports: [out] }
"#,
    )
    .unwrap();
    assert!(config.subgraphs.is_empty());
    assert_eq!(config.nodes[0].name, "stage/inner");
}

#[test]
fn preflight_rejects_invalid_topology_without_loading_kernels() {
    let error = GraphConfig::preflight_from_yaml(
        r#"
nodes:
  - { kernel: NotLinkedYet, input_ports: [missing] }
"#,
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("nodes[0].input_ports[0]"),
        "{error}"
    );
}

#[test]
fn preflight_rejects_duplicate_subgraph_input_boundary_names() {
    let error = GraphConfig::preflight_from_yaml(
        r#"
subgraphs:
  DuplicateInput:
    input_ports: [x, x]
    output_ports: [out]
    nodes:
      - { name: inner, kernel: NotLinkedYet, input_ports: [x], output_ports: [out] }
nodes:
  - { name: inst, type: DuplicateInput, input_ports: [left, right], output_ports: [result] }
input_ports: [left, right]
output_ports: [result]
"#,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("subgraphs.DuplicateInput.input_ports"),
        "{error}"
    );
    assert!(
        error.contains("duplicate boundary port name `x`"),
        "{error}"
    );
}

#[test]
fn preflight_rejects_duplicate_subgraph_output_boundary_names() {
    let error = GraphConfig::preflight_from_yaml(
        r#"
subgraphs:
  DuplicateOutput:
    input_ports: [in]
    output_ports: [out, out]
    nodes:
      - { name: inner, kernel: NotLinkedYet, input_ports: [in], output_ports: [out] }
nodes:
  - { name: inst, type: DuplicateOutput, input_ports: [left], output_ports: [first, second] }
input_ports: [left]
output_ports: [first, second]
"#,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("subgraphs.DuplicateOutput.output_ports"),
        "{error}"
    );
    assert!(
        error.contains("duplicate boundary port name `out`"),
        "{error}"
    );
}

#[test]
fn preflight_rejects_duplicate_graph_output_names() {
    let error = GraphConfig::preflight_from_yaml(
        r#"
nodes:
  - { name: pass, kernel: NotLinkedYet, output_ports: [out] }
output_ports: [out, out]
"#,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("output_ports[1]"), "{error}");
    assert!(
        error.contains("graph output port `out` is declared more than once"),
        "{error}"
    );
}

#[test]
fn preflight_accepts_graph_input_as_graph_output() {
    GraphConfig::preflight_from_yaml(
        r#"
input_ports: [value]
output_ports: [value]
"#,
    )
    .unwrap();
}

#[test]
fn preflight_rejects_invalid_executor_and_sync_set() {
    let executor_error = GraphConfig::preflight_from_yaml(
        r#"
executors:
  - { name: host, type: DelegatingExecutor }
nodes:
  - { kernel: Source, executor: host, output_ports: [out] }
"#,
    )
    .unwrap_err();
    assert!(
        executor_error
            .to_string()
            .contains("source nodes cannot run"),
        "{executor_error}"
    );

    let policy_error = GraphConfig::preflight_from_yaml(
        r#"
nodes:
  - kernel: NotLinkedYet
    input_ports: [left, right]
    input_policy: { type: sync_set, sets: [[left]] }
input_ports: [left, right]
"#,
    )
    .unwrap_err();
    assert!(policy_error.to_string().contains("right"), "{policy_error}");
}

#[test]
fn graph_plan_matches_runtime_topology_shape() {
    let config = GraphConfig::from_yaml(
        r#"
nodes:
  - { name: first, kernel: NotLinkedYet, input_ports: [in], output_ports: [mid] }
  - { name: second, kernel: NotLinkedYet, input_ports: [mid], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let plan = GraphPlan::build(config).unwrap();
    assert_eq!(plan.nodes.len(), 2);
    assert_eq!(plan.edges.len(), 3);
    let mid = plan.edges.iter().find(|edge| edge.name == "mid").unwrap();
    assert_eq!(mid.producer, Some(0));
    assert_eq!(mid.consumers, vec![1]);
    assert_eq!(plan.nodes[1].inputs, vec!["mid"]);
}

#[test]
fn graph_plan_accepts_consumer_declared_before_producer() {
    let config = GraphConfig::from_yaml(
        r#"
nodes:
  - { name: a, kernel: NotLinkedYet, input_ports: [in], output_ports: [mid] }
  - { name: c, kernel: NotLinkedYet, input_ports: [out_b], output_ports: [out] }
  - { name: b, kernel: NotLinkedYet, input_ports: [mid], output_ports: [out_b] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let plan = GraphPlan::build(config).unwrap();
    let out_b = plan.edges.iter().find(|edge| edge.name == "out_b").unwrap();
    assert_eq!(out_b.producer, Some(2));
    assert_eq!(out_b.consumers, vec![1]);
}

#[test]
fn graph_plan_rejects_unsupported_source_scheduling_from_parsed_config() {
    let config = GraphConfig::parse(
        r#"
nodes:
  - { name: source, kernel: Source, output_ports: [out], rate: 30, max_in_flight: 2 }
output_ports: [out]
"#,
    )
    .unwrap();
    let error = GraphPlan::build(config).unwrap_err().to_string();
    assert!(
        error.contains("rate cannot be combined with max_in_flight > 1"),
        "{error}"
    );
}

#[test]
fn graph_plan_sync_set_partitions_only_forward_inputs() {
    let config = GraphConfig::parse(
        r#"
nodes:
  - name: feedback
    kernel: NotLinkedYet
    input_ports: [in, feedback]
    output_ports: [out, feedback]
    back_edges: [feedback]
    input_policy: { type: sync_set, sets: [[in]] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let plan = GraphPlan::build(config).unwrap();
    let feedback = plan
        .edges
        .iter()
        .find(|edge| edge.name == "feedback")
        .unwrap();
    assert_eq!(feedback.producer, Some(0));
    assert_eq!(feedback.consumers, vec![0]);
    assert!(!feedback.graph_output);
}

#[test]
fn graph_plan_dot_uses_runtime_topology_theme() {
    let config = GraphConfig::from_yaml(
        r#"
nodes:
  - { name: pass, kernel: NotLinkedYet, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let dot = GraphPlan::build(config).unwrap().to_dot();
    for expected in [
        "rankdir=LR",
        "newrank=true",
        "nodesep=0.35",
        "shape=box",
        "style=\"rounded,filled\"",
        "shape=cds",
        "fillcolor=\"#e8e8e8\"",
        "color=\"#777777\"",
    ] {
        assert!(dot.contains(expected), "missing `{expected}`:\n{dot}");
    }
}

#[test]
fn graph_plan_and_runtime_dot_share_topology_vocabulary() {
    common::register_test_kernels();
    let yaml = r#"
nodes:
  - { name: first, kernel: PassThrough, input_ports: [in], output_ports: [mid] }
  - { name: second, kernel: PassThrough, input_ports: [mid], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#;
    let plan_dot = GraphPlan::build(GraphConfig::from_yaml(yaml).unwrap())
        .unwrap()
        .to_dot();
    let runtime_dot = lmflow::Graph::from_yaml(yaml).unwrap().to_dot();
    for expected in ["first", "second", "PassThrough", "in", "mid", "out"] {
        assert!(
            plan_dot.contains(expected),
            "static DOT missing `{expected}`"
        );
        assert!(
            runtime_dot.contains(expected),
            "runtime DOT missing `{expected}`"
        );
    }
    for expected in [
        "rankdir=LR",
        "newrank=true",
        "shape=box",
        "style=\"rounded,filled\"",
        "shape=cds",
        "fillcolor=\"#e8e8e8\"",
    ] {
        assert!(
            plan_dot.contains(expected),
            "static DOT missing `{expected}`"
        );
        assert!(
            runtime_dot.contains(expected),
            "runtime DOT missing `{expected}`"
        );
    }
}

#[test]
fn graph_plan_diagnostics_match_runtime_warning_categories() {
    let plan = GraphPlan::build(
        GraphConfig::from_yaml(
            r#"
executors:
  - { name: idle, type: ThreadPoolExecutor, num_threads: 3 }
nodes:
  - { name: source, kernel: NotLinked, output_ports: [unused] }
input_ports: [orphan]
output_ports: []
"#,
        )
        .unwrap(),
    )
    .unwrap();
    let diagnostics = plan.diagnostics();
    let codes: Vec<_> = diagnostics
        .iter()
        .map(|diagnostic| diagnostic.code.as_str())
        .collect();
    assert!(codes.contains(&"unconsumed_graph_input"));
    assert!(codes.contains(&"unconsumed_node_output"));
    assert!(codes.contains(&"unused_executor"));
    let dot = plan.to_dot();
    for diagnostic in diagnostics {
        assert!(dot.contains(&diagnostic.code), "{dot}");
        assert!(dot.contains(&diagnostic.message), "{dot}");
    }
}

#[test]
fn preflight_rejects_single_forward_batch_capacity_below_batch_size() {
    let error = GraphConfig::preflight_from_yaml(
        r#"
nodes:
  - { name: source, kernel: NotLinkedYet, output_ports: [mid] }
  - name: batch
    kernel: NotLinkedYet
    input_ports: [mid]
    input_policy: { type: batch, capacity: 2 }
    input_queues: { packets: 1 }
"#,
    )
    .unwrap_err();
    let message = error.to_string();
    for needle in [
        "batch size 2",
        "capacity 1",
        "only forward input port `mid`",
        "can stall",
    ] {
        assert!(message.contains(needle), "{message}");
    }
}

#[test]
fn preflight_accepts_single_forward_batch_with_sufficient_or_unbounded_capacity() {
    for queues in [
        "",
        "    input_queues: { packets: 2 }\n",
        "    input_queues: { packets: 3 }\n",
        "    input_queues: { packets: 1, ports: { mid: { packets: 0 } } }\n",
        "    input_queues: { packets: 1, ports: { mid: { packets: 2 } } }\n",
    ] {
        let yaml = format!(
            r#"
nodes:
  - {{ name: source, kernel: NotLinkedYet, output_ports: [mid] }}
  - name: batch
    kernel: NotLinkedYet
    input_ports: [mid]
    input_policy: {{ type: batch, capacity: 2 }}
{queues}"#
        );
        GraphConfig::preflight_from_yaml(&yaml).unwrap_or_else(|error| panic!("{queues}: {error}"));
    }
}

#[test]
fn preflight_rejects_small_batch_queue_with_one_forward_port_and_back_edge() {
    let error = GraphConfig::preflight_from_yaml(
        r#"
nodes:
  - name: batch
    kernel: NotLinkedYet
    input_ports: [in, feedback]
    output_ports: [out]
    back_edges: [feedback]
    input_policy: { type: batch, capacity: 2 }
    input_queues: { packets: 1 }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("only forward input port `in`"),
        "{error}"
    );
}

#[test]
fn graph_plan_warns_for_multi_input_batch_capacity_below_batch_size() {
    let plan = GraphPlan::build(
        GraphConfig::from_yaml(
            r#"
nodes:
  - name: batch
    kernel: NotLinkedYet
    input_ports: [left, right]
    input_policy: { type: batch, capacity: 3 }
    input_queues:
      packets: 2
      ports:
        right: { packets: 4 }
input_ports: [left, right]
"#,
        )
        .unwrap(),
    )
    .unwrap();
    let warning = plan
        .diagnostics()
        .into_iter()
        .find(|diagnostic| diagnostic.code == "batch_queue_capacity_below_batch_size")
        .expect("multi-input batch capacity warning");
    assert!(warning.message.contains("`left`=2"), "{}", warning.message);
    assert!(
        !warning.message.contains("`right`=4"),
        "{}",
        warning.message
    );
    assert!(plan
        .to_dot()
        .contains("batch_queue_capacity_below_batch_size"));
}

fn make_node(
    name: impl Into<String>,
    input_ports: Vec<String>,
    output_ports: Vec<String>,
    back_edges: Vec<String>,
) -> NodeConfig {
    let mut node = NodeConfig::default();
    node.name = name.into();
    node.kernel = "NotLinkedYet".to_string();
    node.input_ports = input_ports;
    node.output_ports = output_ports;
    node.back_edges = back_edges;
    node
}

fn build_deep_chain_config(
    depth: usize,
    cycle_target: Option<usize>,
    mark_back_edge: bool,
) -> GraphConfig {
    let mut nodes = Vec::with_capacity(depth);
    for i in 0..depth {
        let mut input_ports = vec![format!("s{i}")];
        let mut back_edges = Vec::new();
        if cycle_target == Some(i) {
            let feedback = format!("s{depth}");
            if mark_back_edge {
                back_edges.push(feedback.clone());
            }
            input_ports.push(feedback);
        }
        nodes.push(make_node(
            format!("n{i}"),
            input_ports,
            vec![format!("s{}", i + 1)],
            back_edges,
        ));
    }
    GraphConfig {
        nodes,
        input_ports: vec!["s0".to_string()],
        output_ports: vec![format!("s{depth}")],
        ..GraphConfig::default()
    }
}

fn run_on_small_stack<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    std::thread::Builder::new()
        .name("deep-graph-plan-test".to_string())
        .stack_size(512 * 1024)
        .spawn(f)
        .expect("spawn bounded-stack thread")
        .join()
        .expect("bounded-stack thread should not panic or overflow")
}

#[test]
fn graph_plan_accepts_deep_linear_dag_without_stack_overflow() {
    const DEPTH: usize = 12_000;
    let plan = run_on_small_stack(|| GraphPlan::build(build_deep_chain_config(DEPTH, None, false)))
        .expect("deep valid DAG should build without overflowing the stack");
    assert_eq!(plan.nodes.len(), DEPTH);
}

#[test]
fn graph_plan_rejects_deep_cycle_without_stack_overflow() {
    const DEPTH: usize = 12_000;
    let root_err =
        run_on_small_stack(|| GraphPlan::build(build_deep_chain_config(DEPTH, Some(0), false)))
            .expect_err("deep cycle back to root must be rejected");
    match root_err {
        Error::InvalidArg(message) => assert_eq!(
            message,
            "topology cycle: node `n0` -> ... -> `n11999`; mark a feedback input with `back_edges`"
        ),
        other => panic!("expected Error::InvalidArg, got {other:?}"),
    }

    let interior_err = run_on_small_stack(|| {
        GraphPlan::build(build_deep_chain_config(DEPTH, Some(DEPTH / 2), false))
    })
    .expect_err("deep cycle back to interior node must be rejected");
    match interior_err {
        Error::InvalidArg(message) => assert_eq!(
            message,
            "topology cycle: node `n6000` -> ... -> `n11999`; mark a feedback input with `back_edges`"
        ),
        other => panic!("expected Error::InvalidArg, got {other:?}"),
    }
}

#[test]
fn graph_plan_accepts_deep_feedback_loop_with_back_edge() {
    const DEPTH: usize = 12_000;
    let plan =
        run_on_small_stack(|| GraphPlan::build(build_deep_chain_config(DEPTH, Some(0), true)))
            .expect("deep feedback loop with explicit back_edges should build");
    assert_eq!(plan.nodes.len(), DEPTH);
}

#[test]
fn graph_plan_cycle_check_handles_diamond_parallel_edges_disconnected_and_self_loop() {
    // Diamond with parallel edges between the same producer and consumer is a valid DAG.
    let diamond = GraphConfig {
        nodes: vec![
            make_node(
                "split",
                vec!["in".to_string()],
                vec!["A:a1".to_string(), "B:a2".to_string(), "C:b".to_string()],
                vec![],
            ),
            make_node(
                "left",
                vec!["A:a1".to_string(), "B:a2".to_string()],
                vec!["l_out".to_string()],
                vec![],
            ),
            make_node(
                "right",
                vec!["b".to_string()],
                vec!["r_out".to_string()],
                vec![],
            ),
            make_node(
                "join",
                vec!["L:l_out".to_string(), "R:r_out".to_string()],
                vec!["out".to_string()],
                vec![],
            ),
        ],
        input_ports: vec!["in".to_string()],
        output_ports: vec!["out".to_string()],
        ..GraphConfig::default()
    };
    let plan = GraphPlan::build(diamond).expect("diamond with parallel edges is acyclic");
    assert_eq!(plan.nodes.len(), 4);

    // Disconnected graph where the first component is acyclic and the second has a cycle.
    let disconnected_cycle = GraphConfig {
        nodes: vec![
            make_node(
                "acyclic_a",
                vec!["in".to_string()],
                vec!["mid".to_string()],
                vec![],
            ),
            make_node(
                "acyclic_b",
                vec!["mid".to_string()],
                vec!["out".to_string()],
                vec![],
            ),
            make_node(
                "cyc_a",
                vec!["y".to_string()],
                vec!["x".to_string()],
                vec![],
            ),
            make_node(
                "cyc_b",
                vec!["x".to_string()],
                vec!["y".to_string()],
                vec![],
            ),
        ],
        input_ports: vec!["in".to_string()],
        output_ports: vec!["out".to_string()],
        ..GraphConfig::default()
    };
    let err = GraphPlan::build(disconnected_cycle).expect_err("disconnected cycle must fail");
    match err {
        Error::InvalidArg(message) => assert_eq!(
            message,
            "topology cycle: node `cyc_a` -> ... -> `cyc_b`; mark a feedback input with `back_edges`"
        ),
        other => panic!("expected Error::InvalidArg, got {other:?}"),
    }

    // Self-loop without back_edges must be rejected with the node's own label.
    let self_loop = GraphConfig {
        nodes: vec![make_node(
            "self_node",
            vec!["in".to_string(), "loop_sig".to_string()],
            vec!["loop_sig".to_string()],
            vec![],
        )],
        input_ports: vec!["in".to_string()],
        output_ports: vec!["loop_sig".to_string()],
        ..GraphConfig::default()
    };
    let err = GraphPlan::build(self_loop).expect_err("self-loop must fail");
    match err {
        Error::InvalidArg(message) => assert_eq!(
            message,
            "topology cycle: node `self_node` -> ... -> `self_node`; mark a feedback input with `back_edges`"
        ),
        other => panic!("expected Error::InvalidArg, got {other:?}"),
    }
}
