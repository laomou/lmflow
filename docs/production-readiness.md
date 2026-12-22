# Production readiness

## Performance benchmarks

Run the Rust benchmark suites from `lmflow/core`:

```sh
cargo bench --bench packet
cargo bench --bench dispatch
cargo bench --bench throughput
cargo bench --bench route_metadata
```

`route_metadata` measures:

- metadata lookup, key enumeration, and metadata-only copy-on-write;
- `type: route` first/all mode throughput;
- route predicate cost as rule count grows from 1 to 16.

Use Criterion's saved reports for regression tracking. Compare the same profile, CPU governor,
thread count, and payload sizes; benchmark numbers from different machines are not directly
comparable.

The production Python example also exercises the complete path:

```sh
PYTHONPATH=.pydeps:lmflow/python python3 \
  lmflow/examples/python/production_route_async/production_route_async.py
```

## Cross-language metadata API

| Capability | Rust | C | C++ | Python |
| --- | --- | --- | --- | --- |
| Set scalar/string | `Packet::set_metadata` | `lmflow_packet_set_metadata_*` | `Packet::SetMetadata` | `Packet.set_metadata` |
| Read scalar/string | `metadata_value` | `lmflow_packet_metadata_*` | `Packet::Metadata` | `Packet.metadata` |
| Test key existence | `has_metadata` | `lmflow_packet_has_metadata` | `Packet::HasMetadata` | `Packet.has_metadata` |
| Remove key | `remove_metadata` | `lmflow_packet_remove_metadata` | `Packet::RemoveMetadata` | `Packet.remove_metadata` |
| Enumerate keys | `metadata_keys` | `metadata_count/key_at` | `Packet::MetadataKeys` | `Packet.metadata_keys` |

The C ABI `LMFlowPacket` layout is unchanged. Metadata is stored in a separate copy-on-write map;
adding, removing, or enumerating metadata never copies the payload.

Supported values are bool, signed 64-bit integer, double, and UTF-8 string. Metadata setters require
an owned engine packet. Borrowed input packets should be copied or taken before mutation.

## Diagnostics and operation

Use static validation before deployment:

```sh
lmflow check-config graph.yaml --json
lmflow check-config graph.yaml --dot > plan.dot
```

For self-contained CLI runs, export runtime diagnostic DOT and a Chrome Trace directly from `lmflow run`:

```sh
lmflow run graph.yaml --trace trace.json --diag-dot diag.dot --json
```

`--trace <path>` automatically enables a bounded trace ring (`65536` entries) when `trace_capacity` is unset in YAML (or preserves an explicit `trace_capacity`), and both `--trace` and `--diag-dot` are still written on controlled runtime failures so you can inspect failure timelines and backpressure state.

Use runtime diagnostics from host code during a canary run:

```python
graph.to_dot(lmflow.DotView.DIAGNOSTICS)
```

The diagnostic graph includes queue/backpressure state, executor saturation, route rule hit counts,
default/unmatched/drop/error counters, missing metadata observations, and predicate evaluation errors.

### Execution timeline (Chrome trace)

The diagnostic DOT above aggregates timing (total/max/percentile per node). To see a *timeline* — which
node ran when, on which worker thread, and for how long — enable a bounded per-invocation trace ring and
export it as Chrome Trace Event Format:

```yaml
trace_capacity: 4096   # bounded event-ring size in entries; 0 = off (default)
```

```python
open("trace.json", "w").write(graph.to_chrome_trace())   # open in chrome://tracing or perfetto
```

Every Initialize/BeginRun/Process/EndRun/Shutdown callback records one span; the ring drops the oldest entry when full, so memory
stays bounded — the capacity is in *entries*, and one span is 40 bytes, so 4096 entries is about 160 KB.
Enabling it forces `stats: full` (per-call timing is required), so it is a profiling aid,
not a steady-state production setting. The same export is available from C
(`lmflow_graph_to_chrome_trace`) and the Rust `Graph`. With tracing off, the exporter returns a valid
empty trace.

Recommended production checks:

1. Keep `input_queues.packets` bounded for every real-time branch.
2. Set `stats: basic` by default; use `stats: full` for latency/CoW investigations.
3. Add a `default` route or explicitly choose `unmatched: drop/error`.
4. Export diagnostic DOT at startup, during a canary, and after shutdown.
5. Close graph inputs before `wait_done`; use `run_async`/`events` in asyncio applications.

## Failure triage

- **High queue depth / blocked ports**: increase downstream capacity only after checking executor
  saturation; otherwise reduce input rate or use a lossy `fixed_size` policy.
- **Route unmatched grows**: inspect metadata keys and types with `Packet.metadata_keys()` and
  compare the condition summary in `check-config --json`.
- **Predicate evaluation errors**: verify numeric comparisons use i64/f64 and `contains` uses strings.
- **Async task cancellation**: cancel the graph, wait for the configured grace period, then call
  `close()` as the synchronous final cleanup fallback.
- **Cross-language metadata mismatch**: keep values within the four language-neutral types and avoid
  host objects; the packet payload remains a separate zero-copy object.


## Single-host deployment

Maintained Docker and systemd reference files, a finite smoke-test graph, and a deterministic static validation script are available in [`deploy/single-host/`](../deploy/single-host/README.md). The examples preserve the in-process Runtime model and keep process supervision in the host/container layer. They explicitly distinguish process liveness from graph readiness; the current CLI does not provide a live health endpoint.


## Host-facing health and readiness contract

LMFlow exposes lifecycle and diagnostic primitives; the embedding application owns the health endpoint, supervisor integration, readiness policy, and any external dependency checks. The Core does not run an HTTP server and the one-shot CLI is not a live health service.

### Signals and ownership

Keep three independent signals rather than collapsing them into one boolean:

1. **Liveness (host-owned):** whether the process and its control/event loop are responsive. A graph state of `Running` is not proof that the host event loop is responsive, and a blocked native callback cannot be forcibly preempted by LMFlow.
2. **Readiness (host-owned, informed by Runtime):** whether the host is prepared to accept new work. Require successful configuration/plugin preflight, graph construction, required external dependency checks, and a successful `Graph::start()`. Clear readiness before reset, drain, cancellation, or final shutdown. A graph that has completed or is draining is not ready for new work.
3. **Runtime condition (Runtime-reported):** lifecycle state, run termination, cleanup report, and queue/node diagnostics. These explain what the graph is doing; they do not replace process liveness.

### State mapping

Rust exposes `Graph::state()` / `State`; the stable C ABI exposes `lmflow_graph_state()` / `LMFlowGraphState`. The C numeric values are part of the existing ABI:

| Runtime state | C value | Suggested host interpretation |
|---|---:|---|
| `Created` | 0 | Not ready; the C handle has not yet been initialized with a graph. |
| `Initialized` | 1 | Graph constructed and configuration/contract validation passed, but `start()` has not successfully completed. Not ready. |
| `Running` | 2 | `start()` completed successfully and the run is active. Eligible for readiness if host-owned prerequisites also pass. |
| `Draining` | 3 | Inputs are closed while queued/in-flight work drains. Liveness may remain healthy; not ready for new work. |
| `Terminated` | 4 | Run is terminal. Classify it using the immutable termination reason; never infer success from this state alone. |

The Rust `Graph::from_config` path creates an `Initialized` graph. Kernel `Initialize` and `BeginRun` callbacks execute as part of `start()`; therefore construction alone is not readiness. A failed `start()` must leave the host not-ready and preserve the returned startup error. A fatal kernel `Initialize` / `BeginRun` failure is terminal for that graph instance; build a new graph rather than assuming `reset()` can recover it. Correctable precondition failures (for example, a missing required side packet) may be fixed and `start()` retried where the API permits.

### Termination and cleanup are separate

Rust exposes `Graph::termination() -> Option<RunTermination>` and `Graph::cleanup_report()`. The first termination claim is immutable for that run:

- `Normal`: graph completed normally.
- `Error(error)`: graph terminated because of its primary runtime error.
- `Cancelled`: cancellation won the termination race.

Cleanup failures are collected independently in `CleanupReport` (for example, `EndRun` or `Shutdown` callback failures). Do not overwrite a primary `Error` or `Cancelled` result with a cleanup error, and do not report a normal completion as fully clean if the cleanup report is non-empty. Hosts should publish both fields separately, for example `termination=normal` and `cleanup_failures=1`.

The stable C ABI provides corresponding surfaces: `lmflow_graph_termination()` with `LMFLOW_TERMINATION_NORMAL/ERROR/CANCELLED` (returning `LMFLOW_ERR_WOULD_BLOCK` until a termination reason has been claimed), `lmflow_graph_cleanup_report_json()`, and `lmflow_graph_last_error()`. Strings returned through `error_out` and `lmflow_graph_cleanup_report_json()` point to thread-local engine-owned buffers that are overwritten by subsequent calls on the same thread; copy them if they must outlive the call. Use `lmflow_graph_last_error()` for graph-associated diagnostics; `lmflow_last_error()` is thread-local and is not a substitute for reading an error produced on a worker thread.

### Backpressure is not automatically failure

The public graph states do not contain a separate `Backpressured` state. A graph may remain `Running` while bounded queues apply backpressure or a producer waits for downstream capacity. Treat that as a runtime condition, not an automatic failure or liveness failure. Hosts may expose a degraded condition or withdraw readiness only under an explicit workload-specific policy (for example, sustained queue saturation beyond an operational threshold).

Use existing diagnostics rather than inventing a second status counter: Rust diagnostic DOT via `Graph::to_dot_with_view(DotView::Diagnostics)`; C node/queue statistics such as `lmflow_graph_node_stats()`, queue-depth and dropped-count queries; and the existing total-queued/backpressure fields. `wait_until_idle_timeout()` reports a momentary absence of in-flight work; it does not mean the graph is complete, the host is live, or the graph is ready.

### Start, reset, drain, and shutdown transitions

- **Build:** after `Graph::from_config`, state is `Initialized`; keep readiness false.
- **Start:** set readiness false while `start()` runs. Set it true only after `start()` returns `Ok(())`, state is `Running`, and host-owned prerequisites pass. If startup fails, keep readiness false and record the startup error plus any cleanup report.
- **Drain/cancel:** withdraw readiness before closing inputs or calling `cancel()`. Cancellation stops scheduling new work but does not preempt a callback already executing. Wait for completion before assuming the graph is quiescent.
- **Reset:** `reset()` requires a terminated, idle graph and clears per-run state/statistics. Withdraw readiness before calling it; a successful reset returns to `Initialized`, not ready. Re-run `start()` and repeat host prerequisite checks before publishing readiness again. Reset is not available after final instance shutdown or a failed lifecycle initialization.
- **Shutdown:** withdraw readiness first. `shutdown()` cancels an active run if necessary, waits for it to drain, then performs final instance cleanup. Publish the primary termination and cleanup report separately. A graph that has undergone final shutdown cannot be started again; construct a new graph.

### Embedding-host example (Rust)

This example shows classification using existing public APIs; the host still owns liveness and external dependency checks:

```rust
use lmflow::{Graph, RunTermination, State};

fn graph_condition(graph: &Graph) -> &'static str {
    match graph.state() {
        State::Created => "not_ready",
        State::Initialized => "starting_not_ready",
        State::Running => "running",
        State::Draining => "draining_not_ready",
        State::Terminated => match graph.termination() {
            Some(RunTermination::Normal) => "completed",
            Some(RunTermination::Cancelled) => "cancelled",
            Some(RunTermination::Error(_)) => "failed",
            None => "terminal_reason_unavailable",
        },
    }
}

// Host lifecycle outline:
// 1. Check config, load required plugins, and check external dependencies.
// 2. Build Graph; keep readiness=false while state is Initialized.
// 3. Call graph.start(); on Err, keep readiness=false and report the startup
//    error separately from graph.cleanup_report().
// 4. Publish readiness only after start() succeeds and state is Running.
// 5. Before drain/reset/shutdown, withdraw readiness. After reset, start again
//    before publishing readiness for the next run.
// 6. On termination, publish graph.termination() and graph.cleanup_report()
//    as separate fields.
```

### CLI boundary and metrics ownership

`lmflow check-config graph.yaml --json` is a static preflight, not a live readiness probe. `lmflow run graph.yaml --json` reports the outcome of one self-contained execution after it finishes; it does not expose a continuously queryable service state. Do not use a second `lmflow run` invocation as a health check for an already-running graph.

Prometheus / OpenTelemetry export remains owned by [issue #553](https://github.com/lmflow-ai/lmflow/issues/553). This contract defines lifecycle/readiness semantics only and adds no metrics pipeline, HTTP server, daemon, or Core API.
