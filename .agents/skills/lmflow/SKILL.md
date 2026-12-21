---
name: lmflow
description: Author, validate, run, and debug LMFlow dataflow graphs with the lmflow CLI. Use when working with LMFlow graph YAML, task parameters, graph ports, executors, input policies, conditional route nodes, inline blocks, subgraphs, feedback edges, FileSource/FileSink, bundled or FFmpeg kernels, or CLI JSON output.
---

# LMFlow usage

LMFlow is a dataflow-graph engine. A graph YAML file declares nodes, ports,
executors, and scheduling policies. The `lmflow` CLI validates plans, runs
self-contained graphs, and lists registered kernels.

Download LMFlow from <https://github.com/laomou/lmflow/releases>.

This skill covers **usage only**: author, validate, run, and debug graphs with
an installed `lmflow` executable. Leave installers, download automation,
release validation, and source builds out of scope unless the user asks for
them.

## Preflight

```bash
lmflow --version
lmflow kernels --json
lmflow --help
```

Treat `lmflow kernels --json` as the source of truth for kernels available in
the current executable. The CLI registers built-in Rust `FileSource` and
`FileSink` and loads shared-library plugins from `kernels/` beside the
executable and from `LMFLOW_KERNEL_PATH` (the current working directory is
never searched). `check-config`, `run`, and `kernels` all load plugins at
startup; `--help` and `--version` do not.

## Standard workflow

1. Inspect the graph YAML to identify sources, transforms, routes/blocks,
   sinks, task `${key}` placeholders, and any top-level `input_ports` /
   `output_ports`.
2. Validate the plan before running:

   ```bash
   lmflow check-config graph.yaml --json
   ```

   Pass task parameters after `--` when the graph uses `${key}` placeholders.
   `check-config` loads plugins, substitutes parameters, resolves `include`,
   expands subgraphs, and validates topology and constraints without
   instantiating kernels, querying the kernel registry, or starting threads.
3. Fix every reported error and review every entry in `diagnostics` (such as
   unconsumed ports, shadowed route rules, or batch queue-capacity warnings)
   until no unexpected issues remain.
4. Run a self-contained graph (empty top-level `input_ports` and
   `output_ports`):

   ```bash
   lmflow run graph.yaml --json
   ```

   Host-driven graphs with top-level ports are valid for `check-config` but
   must be driven through an SDK rather than `lmflow run`. `run` calls
   `shutdown()` after completion, so cleanup failures also fail the command.
5. Verify stdout JSON (`"ok": true`), reported counters, and produced output
   files. JSON goes to stdout; engine and kernel logs go to stderr.

## CLI quick reference

```text
lmflow check-config <graph.yaml> [--json|--dot] [-- <key=value>...]
lmflow run <graph.yaml> [--json] [-- <key=value>...]
lmflow kernels [--json]
lmflow --help | --version
```

Exit codes: `0` success, `1` plugin/configuration/runtime/shutdown failure,
`2` usage error, `130` interrupted.

Read [references/cli.md](references/cli.md) for JSON output schemas (including
numeric failure codes vs string warning codes), `${key}` task-parameter rules,
`FileSource`/`FileSink` semantics, and plugin loading details.

## Graph authoring essentials

- Declare nodes under `nodes`; give each node a unique `name` and exactly one
  of `kernel` (registered kernel), `type` (subgraph name or built-in `route`),
  or `block` (inline linear chain).
- Edges are implicit: matching an upstream `output_ports` name to a downstream
  `input_ports` name creates an edge. Every edge name has exactly one producer,
  and flat port indices follow YAML declaration order.
- `FileSource` and `FileSink` exchange one `i64` per line and resolve relative
  `options.path` against the graph YAML file. All other file kernels
  (`ImageRead`, `ImageWrite`, `ImageSequence*`, FFmpeg file kernels) resolve
  relative paths against the process working directory.
- `max_in_flight > 1` requires a `ThreadPoolExecutor` with more than one
  thread; safe Rust kernels, `block` nodes, `rate`-limited sources, and
  `DelegatingExecutor` nodes require serial execution (`max_in_flight: 1`).
- `back_edges` turns a cyclic input into a capacity-1 latest-value register
  excluded from triggering, alignment, and termination; the node still needs at
  least one forward input.

Read [references/graph.md](references/graph.md) when editing topology,
`type: route`, `block`, executors, `input_policy`, `input_queues`,
`include`/`subgraphs`, or `back_edges`.

## Common failure modes

- **Plugin load failure before validation:** `check-config`, `run`, and
  `kernels` load `kernels/` and `LMFLOW_KERNEL_PATH` at startup; an unreadable
  directory, missing symbol, or ABI mismatch exits `1` before parsing YAML.
- **Unknown kernel:** verify exact case-sensitive names with
  `lmflow kernels --json`.
- **Host-driven graph rejected by `run`:** remove top-level `input_ports` /
  `output_ports`, swap in file source/sink nodes, or run `check-config` only.
- **Missing or duplicate producer:** match edge names exactly and keep one
  producer per edge name.
- **Cycle or all-back-edge node:** mark the feedback input in `back_edges` and
  keep at least one forward input on that node.
- **Executor / policy / block / route preflight rejection:** check `rate`
  (source-only, `max_in_flight <= 1`), `DelegatingExecutor` (no threads, no
  source nodes, `max_in_flight <= 1`), `input_queues` (mutually exclusive with
  `fixed_size` and `back_edges`), and `stats` vs legacy `stats_timing`.
- **Parameter error:** pass every `${key}` as `key=value` after `--`, omit
  unused keys, and place placeholders only in scalar values (never mapping keys).
- **Unexpected file path:** only `FileSource`/`FileSink` resolve relative paths
  from the YAML file; prefer absolute paths for image/media kernels when the
  working directory may vary.

## References

- [references/cli.md](references/cli.md) — Open when parsing CLI JSON output,
  using `${key}` task parameters, configuring `FileSource`/`FileSink`, or
  debugging plugin/shutdown failures.
- [references/graph.md](references/graph.md) — Open when authoring or fixing
  graph YAML: top-level/node fields, `type: route`, inline `block`, executors,
  `input_policy`, `input_queues`, `include`/`subgraphs`, `back_edges`, and
  the preflight validation checklist.
- [references/kernels.md](references/kernels.md) — Open when selecting bundled
  or optional FFmpeg kernels, checking kernel options/caveats, or adapting
  complete YAML and Python recipes.
