# LMFlow CLI usage

## Commands

```text
lmflow check-config <graph.yaml> [--json|--dot] [-- <key=value>...]
lmflow run <graph.yaml> [--json] [-- <key=value>...]
lmflow kernels [--json]
lmflow --help | --version
```

- `check-config` loads kernel plugins, parses YAML, substitutes task
  parameters, resolves `include`, expands subgraphs, and validates the graph
  plan. It does not instantiate kernels, look up kernel names in the registry,
  or start worker threads.
- `run` loads kernel plugins, builds and runs a self-contained graph, waits for
  completion, and calls `graph.shutdown()`. Both runtime failures and
  `shutdown()` cleanup failures return exit code `1`.
- `kernels [--json]` loads kernel plugins and lists user-visible registered
  kernels (internal primitives under the `__lmflow.` namespace such as
  `__lmflow.route` and `__lmflow.block` are filtered out).
- `--dot` is valid only with `check-config` and emits Graphviz DOT
  (mutually exclusive with `--json`).

Exit codes: `0` success, `1` plugin/configuration/runtime/shutdown failure,
`2` usage error, `130` interrupted.

## Plugin discovery

`check-config`, `run`, and `kernels` load plugins before executing the
subcommand (`--help` and `--version` skip plugin loading):

- Discovery scans `kernels/` beside the `lmflow` executable first, then each
  directory in `LMFLOW_KERNEL_PATH` (separated by `:` on Unix, `;` on Windows).
- Scanning is non-recursive, deterministic (sorted canonical paths, deduplicated),
  and **never** searches the current working directory.
- A missing plugin directory is ignored; an unreadable directory, missing
  entrypoint, ABI mismatch (requires plugin ABI 3 and core ABI 6), or duplicate
  kernel registration fails the command with exit code `1`.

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

## Run workflow (`run`)

```bash
lmflow run graph.yaml
lmflow run graph.yaml --json
lmflow run task.yaml --json -- input=numbers.txt output=doubled.txt factor=2
```

`run` requires at least one node and rejects top-level graph `input_ports` or
`output_ports`. For host-driven graphs, validate with `check-config` and drive
execution through an SDK.

Successful `run --json` output:

```json
{
  "ok": true,
  "path": "graph.yaml",
  "nodes": 3,
  "elapsed_ms": 12,
  "counters": {
    "FileSource.records": 3,
    "FileSink.records": 3
  }
}
```

JSON is written exclusively to stdout; engine and kernel logs go to stderr.
After the graph terminates, `run` calls `graph.shutdown()`: if the run succeeded
but cleanup fails, `run` reports the first cleanup error and exits `1`. If the
run already failed, cleanup warnings are printed to stderr while preserving the
original run error.

## Listing kernels (`kernels`)

```bash
lmflow kernels
lmflow kernels --json
```

`kernels --json` output:

```json
{
  "schema_version": 1,
  "kernels": [
    { "name": "FileSink", "language": "Rust" },
    { "name": "FileSource", "language": "Rust" }
  ]
}
```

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

1. Run `lmflow check-config graph.yaml --json` and inspect both errors and
   non-fatal `diagnostics`.
2. Run `lmflow kernels --json` to confirm plugin discovery and exact kernel
   names.
3. Verify every edge name has exactly one producer.
4. Verify `run` graphs have empty top-level `input_ports` and `output_ports`.
5. Verify every `${key}` parameter is supplied once and used at least once.
6. Verify relative paths (YAML-relative for `FileSource`/`FileSink`,
   CWD-relative for image/media kernels).
7. Inspect stdout counters and stderr logs after `run` (including any shutdown
   cleanup errors).
8. If a multi-input node stalls, review its `input_policy`, `input_queues`,
   and upstream timestamps.
