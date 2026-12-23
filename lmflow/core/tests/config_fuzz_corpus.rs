//! Deterministic adversarial corpus for YAML graph parsing, graph construction,
//! route rule compilation, and live options JSON patch validation (Issue #534).
//!
//! Every case must either succeed cleanly or return an `Err` without panicking,
//! hanging, or triggering undefined behavior under ASan/Miri.

use lmflow::{Graph, OptionsUpdateMode, Timestamp};

const VALID_BASELINE_YAML: &str = r#"
executors:
  - name: cpu
    type: thread_pool
    threads: 2
nodes:
  - name: src
    kernel: PassThrough
    executor: cpu
    input_ports: [in]
    output_ports: [mid]
  - name: router
    type: route
    executor: cpu
    input_ports: [mid]
    output_ports: [a, b]
    options:
      rules:
        - when: "value > 0"
          to: a
        - default: true
          to: b
"#;

/// Deterministic splitmix64 PRNG so the mutation corpus is reproducible across runs.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

#[test]
fn yaml_syntax_and_structural_adversarial_corpus_never_panics() {
    let mut deep_mappings = String::new();
    for _ in 0..96 {
        deep_mappings.push_str("a: { ");
    }
    deep_mappings.push_str("b: 1");
    for _ in 0..96 {
        deep_mappings.push_str(" }");
    }

    let mut deep_seq = String::from("nodes:\n");
    for _ in 0..96 {
        deep_seq.push_str("  - [");
    }
    deep_seq.push('1');
    for _ in 0..96 {
        deep_seq.push(']');
    }

    let mut alias_bomb = String::from("a: &a [1, 2]\n");
    for i in 0..16 {
        let prev = if i == 0 {
            "a".to_string()
        } else {
            format!("b{i}")
        };
        let next = format!("b{}", i + 1);
        alias_bomb.push_str(&format!("{next}: &{next} [*{prev}, *{prev}]\n"));
    }
    alias_bomb.push_str("nodes: *b16\n");

    let mut wide_route = String::from(
        "nodes:\n  - name: r\n    type: route\n    input_ports: [in]\n    output_ports: [out]\n    mode: first\n    routes:\n",
    );
    for i in 0..256 {
        wide_route.push_str(&format!(
            "      - to: out\n        when: {{ metadata: x, op: eq, value: {i} }}\n"
        ));
    }

    // Empty / degenerate documents represent an empty graph (zero nodes) and
    // must never panic regardless of whether Graph::from_yaml accepts them.
    for (_label, yaml) in [
        ("empty", ""),
        ("whitespace_only", "   \n\t\r\n  "),
        ("null_root", "null\n"),
        ("empty_nodes", "nodes: []\n"),
    ] {
        let _ = Graph::from_yaml(yaml);
    }

    let adversarial_cases: Vec<(&str, String)> = vec![
        (
            "nul_bytes",
            "nodes:\n  - name: a\0b\n    kernel: PassThrough\n".to_string(),
        ),
        (
            "control_chars",
            "\x01\x02\x03\x07\x1b[31mnodes:\n".to_string(),
        ),
        (
            "unterminated_quote",
            "nodes:\n  - name: \"unterminated\n".to_string(),
        ),
        (
            "tabs_indentation",
            "nodes:\n\t- name: a\n\t  kernel: PassThrough\n".to_string(),
        ),
        ("scalar_root", "just_a_string".to_string()),
        ("seq_root", "- 1\n- 2\n- 3\n".to_string()),
        ("deep_mappings", deep_mappings),
        ("deep_seq", deep_seq),
        ("alias_bomb", alias_bomb),
        (
            "duplicate_node_names",
            r#"
nodes:
  - { name: dup, kernel: PassThrough, input_ports: [in1], output_ports: [out1] }
  - { name: dup, kernel: PassThrough, input_ports: [in2], output_ports: [out2] }
"#
            .to_string(),
        ),
        (
            "duplicate_executor_names",
            r#"
executors:
  - { name: e, type: thread_pool, threads: 1 }
  - { name: e, type: thread_pool, threads: 2 }
nodes:
  - { name: n, kernel: PassThrough, executor: e, input_ports: [in], output_ports: [out] }
"#
            .to_string(),
        ),
        (
            "unknown_executor",
            r#"
nodes:
  - { name: n, kernel: PassThrough, executor: missing, input_ports: [in], output_ports: [out] }
"#
            .to_string(),
        ),
        (
            "unknown_kernel",
            r#"
nodes:
  - { name: n, kernel: DefinitelyNotRegistered_534, input_ports: [in], output_ports: [out] }
"#
            .to_string(),
        ),
        (
            "zero_threads_executor",
            r#"
executors:
  - { name: e, type: thread_pool, threads: 0 }
nodes:
  - { name: n, kernel: PassThrough, executor: e, input_ports: [in], output_ports: [out] }
"#
            .to_string(),
        ),
        (
            "negative_threads_executor",
            r#"
executors:
  - { name: e, type: thread_pool, threads: -5 }
nodes:
  - { name: n, kernel: PassThrough, executor: e, input_ports: [in], output_ports: [out] }
"#
            .to_string(),
        ),
        (
            "self_loop_without_back_edge",
            r#"
nodes:
  - { name: n, kernel: PassThrough, input_ports: [loop], output_ports: [loop] }
"#
            .to_string(),
        ),
        (
            "two_node_cycle_without_back_edge",
            r#"
nodes:
  - { name: a, kernel: PassThrough, input_ports: [y], output_ports: [x] }
  - { name: b, kernel: PassThrough, input_ports: [x], output_ports: [y] }
"#
            .to_string(),
        ),
        (
            "dangling_back_edge",
            r#"
back_edges: [nonexistent]
nodes:
  - { name: a, kernel: PassThrough, input_ports: [in], output_ports: [out] }
"#
            .to_string(),
        ),
        (
            "overflow_capacity",
            r#"
nodes:
  - name: a
    kernel: PassThrough
    input_ports: [in]
    output_ports: [out]
    queue_capacity: 1844674407370955161500
"#
            .to_string(),
        ),
        (
            "nan_rate_hz",
            r#"
nodes:
  - name: a
    kernel: PassThrough
    input_ports: [in]
    output_ports: [out]
    rate_hz: .nan
"#
            .to_string(),
        ),
        (
            "inf_rate_hz",
            r#"
nodes:
  - name: a
    kernel: PassThrough
    input_ports: [in]
    output_ports: [out]
    rate_hz: .inf
"#
            .to_string(),
        ),
        (
            "negative_rate_hz",
            r#"
nodes:
  - name: a
    kernel: PassThrough
    input_ports: [in]
    output_ports: [out]
    rate_hz: -10.0
"#
            .to_string(),
        ),
        (
            "empty_port_name",
            r#"
nodes:
  - { name: a, kernel: PassThrough, input_ports: [""], output_ports: [out] }
"#
            .to_string(),
        ),
        (
            "duplicate_block_stage_names",
            r#"
nodes:
  - name: blk
    type: block
    input_ports: [in]
    output_ports: [out]
    stages:
      - { name: s, kernel: PassThrough, input_ports: [in], output_ports: [mid] }
      - { name: s, kernel: PassThrough, input_ports: [mid], output_ports: [out] }
"#
            .to_string(),
        ),
        (
            "malformed_route_expr_syntax",
            r#"
nodes:
  - name: r
    type: route
    input_ports: [in]
    output_ports: [a]
    options:
      rules:
        - when: "((((a == 1 && || )))"
          to: a
"#
            .to_string(),
        ),
        (
            "route_target_unknown_port",
            r#"
nodes:
  - name: r
    type: route
    input_ports: [in]
    output_ports: [a]
    options:
      rules:
        - when: "x > 0"
          to: missing_port
"#
            .to_string(),
        ),
        (
            "missing_include_file",
            r#"
includes:
  - /nonexistent/path/to/lmflow_fuzz_subgraph.yaml
nodes:
  - { name: a, kernel: PassThrough, input_ports: [in], output_ports: [out] }
"#
            .to_string(),
        ),
        ("wide_route_256_rules", wide_route),
    ];

    for (label, yaml) in &adversarial_cases {
        let result = Graph::from_yaml(yaml);
        if *label != "wide_route_256_rules" {
            assert!(
                result.is_err(),
                "adversarial YAML case `{label}` unexpectedly constructed a graph"
            );
        } else {
            let _ = result;
        }
    }
}

#[test]
fn deterministic_yaml_mutation_fuzz_loop_never_panics() {
    let mut rng = SplitMix64(0x5340_5340_cafe_babe);
    let seed_bytes = VALID_BASELINE_YAML.as_bytes();

    for _ in 0..256 {
        let mut mutated = seed_bytes.to_vec();
        let edits = 1 + rng.next_usize(6);
        for _ in 0..edits {
            if mutated.is_empty() {
                break;
            }
            match rng.next_usize(5) {
                0 => {
                    let cut = rng.next_usize(mutated.len());
                    mutated.truncate(cut);
                }
                1 => {
                    let idx = rng.next_usize(mutated.len());
                    const TOKENS: &[u8] = b"\0\t\n\r:[]{}&*!|>\"'\\#?%@`09AZaz-";
                    mutated[idx] = TOKENS[rng.next_usize(TOKENS.len())];
                }
                2 => {
                    let start = rng.next_usize(mutated.len());
                    let len = (1 + rng.next_usize(16)).min(mutated.len() - start);
                    mutated.drain(start..start + len);
                }
                3 => {
                    let start = rng.next_usize(mutated.len());
                    let len = (1 + rng.next_usize(24)).min(mutated.len() - start);
                    let chunk = mutated[start..start + len].to_vec();
                    let insert_at = rng.next_usize(mutated.len() + 1);
                    mutated.splice(insert_at..insert_at, chunk);
                }
                _ => {
                    let insert_at = rng.next_usize(mutated.len() + 1);
                    let burst = b"{{[[::**&&!!";
                    mutated.splice(insert_at..insert_at, burst.iter().copied());
                }
            }
        }
        let candidate = String::from_utf8_lossy(&mutated);
        let _ = Graph::from_yaml(&candidate);
    }
}

#[test]
fn live_options_update_adversarial_json_corpus_never_panics() {
    let graph = Graph::from_yaml(
        r#"
nodes:
  - name: r
    type: route
    input_ports: [in]
    output_ports: [a, b]
    mode: first
    routes:
      - to: a
        when: { metadata: x, op: gt, value: 0 }
      - to: b
        default: true
input_ports: [in]
output_ports: [a, b]
"#,
    )
    .expect("valid route graph");

    let mut deep_json = String::new();
    for _ in 0..160 {
        deep_json.push_str("{\"k\":");
    }
    deep_json.push('1');
    for _ in 0..160 {
        deep_json.push('}');
    }

    let bad_payloads: Vec<(&str, &str)> = vec![
        ("empty", ""),
        ("truncated_object", "{\"routes\": ["),
        ("non_object_array", "[1, 2, 3]"),
        ("non_object_scalar", "42"),
        ("non_object_null", "null"),
        ("nul_in_json", "{\"a\": \"\0\"}"),
        ("deep_json", deep_json.as_str()),
        ("invalid_route_rules_type", "{\"routes\": \"not_an_array\"}"),
        (
            "invalid_route_target_port",
            "{\"routes\": [{\"to\": \"does_not_exist\", \"default\": true}]}",
        ),
        (
            "invalid_route_op",
            "{\"routes\": [{\"to\": \"a\", \"when\": {\"metadata\": \"x\", \"op\": \"bogus\", \"value\": 1}}]}",
        ),
        ("empty_routes", "{\"routes\": []}"),
    ];

    for (label, payload) in bad_payloads {
        for mode in [OptionsUpdateMode::MergePatch, OptionsUpdateMode::Replace] {
            let res = graph.update_node_options_ex("r", payload, mode, None);
            assert!(
                res.is_err(),
                "adversarial options payload `{label}` ({mode:?}) unexpectedly succeeded"
            );
        }
    }

    assert!(graph.update_node_options("unknown_node", "{}").is_err());
    assert!(graph
        .update_node_options_ex(
            "r",
            "{\"routes\": [{\"to\": \"a\", \"default\": true}]}",
            OptionsUpdateMode::Replace,
            Some(Timestamp::unset()),
        )
        .is_err());
}
