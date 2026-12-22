# LMFlow CLI usage

## Commands

```text
lmflow check-config <graph.yaml> [--json|--dot] [-- <key=value>...]
lmflow run <graph.yaml> [--json] [--trace <path>] [--diag-dot <path>] [-- <key=value>...]
lmflow kernels [--json] [--contracts]
lmflow plugin <search|install|list|remove|verify> [options]
lmflow --help | --version
```

- `check-config` loads kernel plugins, parses YAML, substitutes task
  parameters, resolves `include`, expands subgraphs, and validates the graph
  plan. It does not instantiate kernels, look up kernel names in the registry,
  or start worker threads.
- `run` loads kernel plugins, builds and runs a self-contained graph, waits for
  completion, exports requested `--trace` / `--diag-dot` artifacts, and calls
  `graph.shutdown()`. Runtime, artifact-write, and `shutdown()` cleanup
  failures return exit code `1`.
- `kernels [--json] [--contracts]` loads kernel plugins and lists user-visible
  registered kernels (internal primitives under `__lmflow.` such as
  `__lmflow.route` and `__lmflow.block` are filtered out). Passing `--contracts`
  statically probes each kernel's ports and `required_side_packets` without
  instantiating kernels.
- `--dot` is valid only with `check-config` (mutually exclusive with `--json`).
- `--trace` and `--diag-dot` are valid only with `run` (accept both
  `--flag <path>` and `--flag=<path>`, and compose freely with `--json`).

Exit codes: `0` success, `1` plugin/configuration/runtime/shutdown/artifact
write failure, `2` usage error, `130` interrupted.

## Plugin discovery

`check-config`, `run`, and `kernels` load plugins before executing the
subcommand (`--help` and `--version` skip plugin loading):

- Discovery scans in deterministic order:
  1. `kernels/` beside the `lmflow` executable,
  2. each directory in `LMFLOW_KERNEL_PATH` (separated by `:` on Unix, `;` on Windows),
  3. host-compatible plugins installed in `$LMFLOW_PLUGIN_HOME` (default `$XDG_DATA_HOME/lmflow/plugins` or `~/.local/share/lmflow/plugins` on Unix, `%LOCALAPPDATA%\lmflow\plugins` on Windows).
- Scanning is non-recursive, deterministic (sorted canonical paths, deduplicated),
  performs **no network I/O**, and **never** searches the current working directory.
- A missing plugin directory is ignored; an unreadable directory, missing
  entrypoint, ABI mismatch (requires plugin ABI 3 and core ABI 6), or duplicate
  kernel registration fails the command with exit code `1`.

## Plugin manager (`lmflow plugin`)

```bash
lmflow plugin search [query] [--json] [--registry <url-or-path>]
lmflow plugin install <name[@tag]|github:owner/repo@tag|archive> [--sha256 <hex>] [--force] [--json]
lmflow plugin list [--json]
lmflow plugin verify [name] [--json]
lmflow plugin remove <name> [--json]
```

- `lmflow plugin` runs **before** dynamic plugin loading so broken or conflicting
  plugins can always be verified or removed.
- Every download verifies SHA-256 against `plugins.json` (default
  `https://lmflow-ai.github.io/lmflow/plugins.json`, override via
  `--registry` or `LMFLOW_PLUGIN_REGISTRY`) or the release's `SHA256SUMS.txt`
  for `github:owner/repo@tag`, then probes Plugin ABI v3 / Core ABI v6 in an
  isolated child process before committing to `$LMFLOW_PLUGIN_HOME`.

## Validation workflow (`check-config`)

```bash
lmflow check-config graph.yaml --json
lmflow check-config graph.yaml --dot
lmflow check-config graph.yaml --json -- input=input.txt output=output.txt
```

Successful `--json` output includes `ok`, `path`, `nodes`, `diagnostics`,
`executors`, `graph_inputs`, `graph_outputs`, `edges`, `subgraphs_expanded`,
and `stats`:

- Each entry in `nodes` reports `name`, `kernel` (`"__lmflow.route"` or
  `"__lmflow.block"` for engine built-ins), `builtin` (`true` for built-in
  primitives, `false` for registered kernels), `type`, `route` (object for
  `type: route`, `null` otherwise), `executor`, `inputs`, `outputs`,
  `input_policy`, `max_in_flight`, `rate_hz`, and `input_queue_packets`.
- `diagnostics` lists non-fatal static plan warnings whose `code` is a
  **string** (for example `"unconsumed_graph_input"`, `"unconsumed_node_output"`,
  `"unused_executor"`, `"batch_queue_capacity_below_batch_size"`,
  `"route_unreachable_unmatched"`, `"route_shadowed_rule"`,
  `"route_duplicate_emit"`). Inspect `diagnostics` even when exit code is `0`.

Failure `--json` output (for `check-config`, `run`, and `kernels`) has this
shape:

```json
{
  "ok": false,
  "path": "graph.yaml",
  "diagnostics": [
    { "code": 1, "message": "..." }
  ]
}
```

Note the type difference: failure `diagnostics[].code` is the **integer** C ABI
status code (`1` invalid arg/config, `2` not found, `3` kernel, `4` panic,
`5` would block, `6` timeout, `7` cancelled, `8` closed, `9` ABI, `10`
unsupported, `11` state), whereas successful `check-config` warning codes are
strings.

## Run workflow (`run`) and profiling artifacts

```bash
lmflow run graph.yaml
lmflow run graph.yaml --json
lmflow run graph.yaml --json --trace trace.json --diag-dot diag.dot
lmflow run graph.yaml --ui
lmflow run graph.yaml --ui 127.0.0.1:9090
lmflow run task.yaml --json -- input=numbers.txt output=doubled.txt factor=2
```

`run` requires at least one node and rejects top-level graph `input_ports` or
`output_ports`. For host-driven graphs, validate with `check-config` and drive
execution through an SDK.

Profiling and live-inspection flags:

- `--trace <path>` / `--trace=<path>`: writes Chrome Trace Event JSON
  (`traceEvents` viewable in `chrome://tracing` or Perfetto UI). When the YAML
  leaves `trace_capacity` at `0`, the CLI enables a bounded ring of `65536`
  events (forcing `stats: full`). Any explicit non-zero `trace_capacity` in YAML
  is preserved.
- `--diag-dot <path>` / `--diag-dot=<path>`: writes a diagnostic Graphviz DOT
  snapshot (`DotView::Diagnostics`) with per-node latency and queue/backpressure
  annotations. When the YAML sets neither `stats` nor `stats_timing`, the CLI
  enables `stats: full` automatically; explicit YAML `stats` settings are
  preserved.
- `--ui [addr]` / `--ui=<addr>`: starts a strictly read-only local HTTP live
  DAG inspector (default `127.0.0.1:8080`, port-only shorthand `:9090`, or
  `127.0.0.1:0` for an ephemeral port; prints the resolved URL to `stderr` so
  `--json` stdout stays clean). Automatically enables `stats: full` and a
  `65536`-event trace ring when left unset. Serves:
  - `GET /`: zero-CDN embedded HTML/SVG/JS live DAG topology, per-node
    p50/p95/p99 latency & drop heatmap, backpressure queue bars, route match
    counters, and Chrome trace download.
  - `GET /api/snapshot`: live `GraphDiagnosticsSnapshot` JSON.
  - `GET /api/trace`: live Chrome Trace Event JSON (`traceEvents`).
  - `GET /metrics`: Prometheus text exposition (`lmflow_graph_*`,
    `lmflow_node_*`, `lmflow_edge_*`, `lmflow_input_queue_*`).
  - Mutating methods (`POST`/`PUT`/`DELETE`/`PATCH`) return `405 Method Not Allowed`.
- Both `--trace` and `--diag-dot` artifacts are exported after execution
  finishes on **both** success and controlled startup/runtime failure paths, so
  post-mortem inspection still has partial traces and queue depths.

Successful `run --json` output (fields `summary` and `artifacts` are additive):

```json
{
  "ok": true,
  "path": "graph.yaml",
  "nodes": 3,
  "elapsed_ms": 12,
  "counters": {
    "FileSource.records": 3,
    "FileSink.records": 3
  },
  "summary": {
    "stats_level": "full",
    "trace_capacity": 65536,
    "processed_total": 6,
    "error_total": 0,
    "peak_queue_depth": 2,
    "backpressure_block_events": 0,
    "backpressure_blocked_us": 0,
    "slowest_node": { "name": "scale", "processed": 3, "errors": 0, "avg_us": 14.2, "max_us": 21, "total_us": 42 },
    "node_stats": []
  },
  "artifacts": {
    "trace": "trace.json",
    "diag_dot": "diag.dot"
  }
}
```

`artifacts` is included when `--trace` or `--diag-dot` was requested (including
on post-build runtime/start failures). JSON is written exclusively to stdout;
engine and kernel logs go to stderr. After the graph terminates, `run` calls
`graph.shutdown()`: if the run succeeded but cleanup fails, `run` reports the
first cleanup error and exits `1`. If the run already failed, cleanup warnings
are printed to stderr while preserving the original run error.

## Listing kernels and contracts (`kernels`)

```bash
lmflow kernels
lmflow kernels --contracts
lmflow kernels --json
lmflow kernels --json --contracts
```

`kernels --json` output (unchanged without `--contracts`):

```json
{
  "schema_version": 1,
  "kernels": [
    { "name": "FileSink", "language": "Rust" },
    { "name": "FileSource", "language": "Rust" }
  ]
}
```

`kernels --json --contracts` attaches a `contract` object to each kernel entry:

```json
{
  "name": "SplitKernel",
  "language": "C++",
  "contract": {
    "status": "dynamic",
    "inputs": [
      { "index": 0, "type": "any", "type_id": 0, "optional": false, "variadic": false }
    ],
    "outputs": [
      { "index": 0, "type": "any", "type_id": 0, "optional": true, "variadic": true }
    ],
    "inputs_dynamic": false,
    "outputs_dynamic": true,
    "required_side_packets": []
  }
}
```

Contract fields:

- `status`: `"declared"` (fixed static contract), `"undeclared"` (no
  `get_contract` callback or empty declaration), `"dynamic"` (inspected port
  counts/names or looped over variadic ports), or `"error"` (isolated contract
  error in `contract.error`; other kernels still list cleanly).
- Port objects carry either `index` (positional) or `tag` + `tag_index`
  (tagged), plus `type` (`"any"`, built-in name, or registered custom type
  name), `type_id`, `optional`, and `variadic`.
- Human-readable `lmflow kernels --contracts` prints compact summaries such as
  `in=[0?:Str] out=[0:Buffer] [dynamic]` or `in=[VIDEO:0:Buffer] side=[calibration]`.

## Task parameters

Use `${key}` in YAML scalar values and pass `key=value` arguments after `--`:

```yaml
nodes:
  - name: source
    kernel: FileSource
    output_ports: [values]
    options:
      path: ${input}

  - name: scale
    kernel: ScaleKernel
    input_ports: [values]
    output_ports: [scaled]
    options:
      factor: ${factor}

  - name: sink
    kernel: FileSink
    input_ports: [scaled]
    options:
      path: ${output}
```

```bash
lmflow run task.yaml --json -- input=numbers.txt output=doubled.txt factor=2
```

Parameter rules:

- Keys match `[A-Za-z_][A-Za-z0-9_]*`; every argument after `--` must use
  `key=value`.
- Missing placeholders, unterminated `${...`, invalid keys, duplicate keys,
  unused parameters, and placeholders in mapping keys are errors.
- YAML comments are ignored during placeholder scanning; placeholders inside
  plain scalars, quoted scalars, flow sequences (`[${port}]`), and block
  scalars are substituted.
- A whole-value placeholder preserves the parameter's parsed YAML scalar type
  (`factor=2` becomes an integer, `enabled=true` becomes a boolean, empty value
  stays `""`). Sequences and mappings supplied as whole-value parameters are
  kept as strings so parameters cannot alter YAML structure.
- Embedded placeholders insert raw text (`output-${name}.txt`).
- Substitution applies recursively to `include`d YAML files and runs before
  relative `FileSource`/`FileSink` path resolution.

## FileSource and FileSink

- **`FileSource`**: requires a non-empty string `options.path`; reads one
  signed 64-bit integer (`i64`) per non-blank line; emits on output port 0;
  increments `FileSource.records`.
- **`FileSink`**: requires a non-empty string `options.path`; consumes `i64`
  on input port 0; creates or truncates the file and writes one value per line;
  increments `FileSink.records`.

`lmflow run` resolves relative `options.path` for `FileSource` and `FileSink`
against the directory of the graph YAML file, not the shell working directory.
Other kernels do not get this rewrite.

## Debugging checklist

1. Run `lmflow kernels --json --contracts` to confirm plugin discovery, exact
   kernel names, port indices/tags, payload types, and `required_side_packets`.
2. Run `lmflow check-config graph.yaml --json` and inspect both errors and
   non-fatal `diagnostics`.
3. Verify every edge name has exactly one producer and compatible producer/
   consumer port types.
4. Verify `run` graphs have empty top-level `input_ports` and `output_ports`.
5. Verify every `${key}` parameter is supplied once and used at least once.
6. Verify relative paths (YAML-relative for `FileSource`/`FileSink`,
   CWD-relative for image/media kernels).
7. Re-run slow or failing pipelines with
   `lmflow run graph.yaml --json --trace trace.json --diag-dot diag.dot` and
   inspect `summary.slowest_node`, `summary.backpressure_block_events`,
   `diag.dot`, `trace.json`, `counters`, and stderr logs.
8. If a multi-input node stalls, review its `input_policy`, `input_queues`,
   and upstream timestamps or `set_next_bound` progression.
