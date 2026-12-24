---
name: lmflow
description: Author, validate, run, profile, and debug LMFlow graph YAML with the lmflow CLI. Use when editing graph configs, ports, executors, input policies, route/block nodes, subgraphs, feedback edges, task parameters, discovering installed kernels and port contracts (lmflow kernels --contracts), or inspecting bottlenecks and backpressure via --trace and --diag-dot.
---

# LMFlow usage

LMFlow is a dataflow-graph engine. A graph YAML file declares nodes, ports,
executors, and scheduling policies. The `lmflow` CLI discovers installed
kernels and their static contracts, validates plans, runs self-contained graphs,
and exports Chrome Trace and diagnostic DOT profiling artifacts.

Install LMFlow via `curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh` (Linux/macOS), `irm https://lmflow-ai.github.io/lmflow/install.ps1 | iex` (Windows), or download archives from <https://github.com/lmflow-ai/lmflow/releases>.

This skill covers **graph usage, validation, execution, and profiling** with an
installed `lmflow` executable. When implementing custom Rust, C++, or Python
kernels or building out-of-tree plugins, use the `lmflow-dev` skill instead.

## Preflight

```bash
lmflow --version
lmflow kernels --json --contracts
lmflow --help
```

Treat `lmflow kernels --json --contracts` as the live source of truth for both
the kernels available in the current executable (including out-of-tree plugins)
and their declared input/output ports, payload types (`I64`, `Buffer`, `any`,
registered custom types), dynamic/variadic arity, and `required_side_packets`.
The CLI registers built-in Rust `FileSource` and `FileSink` and loads plugins
from `kernels/` beside the executable and from `LMFLOW_KERNEL_PATH` (never the
current working directory). `check-config`, `run`, and `kernels` all load
plugins at startup; `--help` and `--version` do not.

## Standard workflow

1. Discover available kernels and exact port contracts with
   `lmflow kernels --json --contracts`, then inspect the graph YAML to identify
   sources, transforms, routes/blocks, sinks, `${key}` task parameters, and any
   top-level `input_ports` / `output_ports`.
2. Validate the static plan before running:

   ```bash
   lmflow check-config graph.yaml --json
   ```

   Pass task parameters after `--` when the graph uses `${key}` placeholders.
   `check-config` loads plugins, substitutes parameters, resolves `include`,
   expands subgraphs, and validates topology and constraints without
   instantiating kernels, querying the kernel registry, or starting threads.
3. Fix every reported error and resolve every unexpected entry in `diagnostics`
   (unconsumed ports, shadowed route rules, batch queue-capacity warnings).
4. Run a self-contained graph (empty top-level `input_ports` and
   `output_ports`):

   ```bash
   lmflow run graph.yaml --json
   ```

   Host-driven graphs with top-level ports are valid for `check-config` and run
   through an SDK rather than `lmflow run`. `run` calls `shutdown()` after
   completion, so cleanup failures also exit `1`.
5. Verify stdout JSON (`"ok": true`), `summary` (`processed_total`,
   `error_total`, `peak_queue_depth`, `backpressure_block_events`,
   `slowest_node`), `counters`, and produced output files. JSON goes to stdout;
   engine and kernel logs go to stderr.

## Profiling and bottleneck debugging

When diagnosing slow nodes, queue buildup, stalls, or backpressure, run with
`--trace` and `--diag-dot`:

```bash
lmflow run graph.yaml --json --trace trace.json --diag-dot diag.dot
```

1. Inspect stdout JSON `summary`: check `slowest_node`, `node_stats`,
   `peak_queue_depth`, `backpressure_block_events`, and
   `backpressure_blocked_us`.
2. Inspect `diag.dot` (diagnostic Graphviz view with per-node timing and
   queue/backpressure annotations) to locate congested edges and slow stages.
   Passing `--diag-dot` enables `stats: full` automatically unless the YAML
   already sets `stats` or `stats_timing`.
3. Inspect `trace.json` (Chrome Trace Event JSON, viewable in
   `chrome://tracing` or Perfetto UI) for per-thread timelines and scheduling
   gaps. Passing `--trace` defaults `trace_capacity` to `65536` when the YAML
   leaves it at `0`.
4. Even when a graph fails during startup or mid-run, `lmflow run` still
   exports any captured `--trace` / `--diag-dot` artifacts and reports their
   paths under `artifacts` in the JSON output.
5. Apply targeted fixes (dedicated `ThreadPoolExecutor`, `max_in_flight > 1`
   for parallel-safe C++ kernels, inline `block` fusion for linear SISO chains,
   `input_queues` / `input_policy` tuning) and re-run to verify improvement.

## CLI quick reference

```text
lmflow plugin search|install|list|verify|remove ...
lmflow check-config <graph.yaml> [--json|--dot] [-- <key=value>...]
lmflow run <graph.yaml> [--ui [addr]] [--ui-control [addr]] [--json] [--trace <path>] [--diag-dot <path>] [-- <key=value>...]
lmflow kernels [--json] [--contracts]
lmflow --help | --version
```

- **Plugin management:** `lmflow plugin search` / `install <name>` fetches SHA-256 verified official plugins (`lmflow-onnx`, `lmflow-ncnn`, `lmflow-whisper`, `lmflow-llama`, `lmflow-tts`) into the CLI plugin directory; `lmflow plugin verify <path>` validates Plugin ABI v3 compatibility.
- **Live Web Inspector & Control Plane:** `--ui [addr]` serves the read-only real-time dashboard; `--ui-control [addr]` enables live node/block-stage options editing and `type: route` hot-switching with atomic rollback (loopback-only by default; non-loopback requires `--ui-control-token` / `LMFLOW_UI_CONTROL_TOKEN`).
- **Deterministic record & replay:** use in-repo `plugins/lmflow-record` (`PacketRecorder`, `PacketReplayer`, `lmflow-record-diff`) to capture live packet streams and diff offline replays.

Exit codes: `0` success, `1` plugin/configuration/runtime/shutdown/artifact
write failure, `2` usage error, `130` interrupted.

Read [references/cli.md](references/cli.md) for JSON output schemas (including
`--contracts`, `--trace`/`--diag-dot` `summary`/`artifacts`, and numeric
failure codes vs string warning codes), `${key}` task-parameter rules,
`FileSource`/`FileSink` semantics, and plugin loading details.

## Graph authoring essentials

- Declare nodes under `nodes`; give each node a unique `name` and exactly one
  of `kernel` (registered kernel), `type` (subgraph name or built-in `route`),
  or `block` (inline linear chain).
- Edges are implicit: matching an upstream `output_ports` name to a downstream
  `input_ports` name creates an edge. Every edge name has exactly one producer,
  and flat port indices follow YAML declaration order.
- Match upstream and downstream payload types against
  `lmflow kernels --json --contracts`. Use `TAG:name` or `TAG:index:name` when
  a kernel declares tagged ports.
- `FileSource` and `FileSink` exchange one `i64` per line and resolve relative
  `options.path` against the graph YAML file. All other file kernels
  (`ImageRead`, `ImageWrite`, `ImageSequence*`, FFmpeg file kernels) resolve
  relative paths against the process working directory.
- `max_in_flight > 1` requires a `ThreadPoolExecutor` with more than one
  thread; safe Rust kernels, `block` nodes, `rate`-limited sources, and
  `DelegatingExecutor` nodes require serial execution (`max_in_flight: 1`).
- `back_edges` turns a cyclic input into a capacity-1 latest-value register
  excluded from triggering, alignment, and termination; the node still needs at
  least one driving input.
- `sticky_inputs` marks an acyclic input (string name or `{ port, require_initial }`)
  as a non-consuming capacity-1 latest-value cache for multi-rate fusion
  (orthogonal to `input_policy`; does not break cycles or affect termination).
- `input_policy: { type: batch, capacity: N, max_wait_ms: M }` flushes partial
  batches after `M` ms (requires `ThreadPoolExecutor`, rejected on `DelegatingExecutor`).

Read [references/graph.md](references/graph.md) when editing topology,
`type: route`, `block`, executors, `input_policy`, `input_queues`,
`include`/`subgraphs`, `back_edges`, or `sticky_inputs`.

## Common failure modes

- **Plugin load failure before validation:** `check-config`, `run`, and
  `kernels` load `kernels/` and `LMFLOW_KERNEL_PATH` at startup; an unreadable
  directory, missing symbol, or ABI mismatch exits `1` before parsing YAML.
- **Unknown kernel or type/port mismatch:** check exact case-sensitive names,
  port indices/tags, payload types, and `required_side_packets` with
  `lmflow kernels --json --contracts`.
- **Host-driven graph rejected by `run`:** remove top-level `input_ports` /
  `output_ports`, swap in file source/sink nodes, or run `check-config` only.
- **Missing or duplicate producer:** match edge names exactly and keep one
  producer per edge name.
- **Cycle or all-back-edge node:** mark the feedback input in `back_edges` and
  keep at least one forward input on that node.
- **Executor / policy / block / route preflight rejection:** check `rate`
  (source-only, `max_in_flight <= 1`), `DelegatingExecutor` (no threads, no
  source nodes, `max_in_flight <= 1`, no `batch.max_wait_ms > 0`), `input_queues`
  (mutually exclusive with `fixed_size`, `back_edges`, and `sticky_inputs`),
  and `stats` vs legacy `stats_timing`.
- **Parameter error:** pass every `${key}` as `key=value` after `--`, omit
  unused keys, and place placeholders only in scalar values (never mapping keys).
- **Unexpected file path:** only `FileSource`/`FileSink` resolve relative paths
  from the YAML file; prefer absolute paths for image/media kernels when the
  working directory may vary.

## References

- [references/cli.md](references/cli.md) — Open when parsing CLI JSON output
  (`check-config`, `run` `summary`/`artifacts`, `kernels --contracts`), using
  `${key}` task parameters, configuring `FileSource`/`FileSink`, or debugging
  plugin/shutdown failures.
- [references/graph.md](references/graph.md) — Open when authoring or fixing
  graph YAML: top-level/node fields, `type: route`, inline `block`, executors,
  `input_policy`, `input_queues`, `include`/`subgraphs`, `back_edges`, and the
  preflight validation checklist.
- [references/kernels.md](references/kernels.md) — Open when selecting bundled
  or optional FFmpeg kernels, checking kernel options/caveats, or adapting
  complete YAML and Python recipes.
