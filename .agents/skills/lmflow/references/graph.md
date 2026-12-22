# LMFlow graph configuration

## Minimal self-contained graph

```yaml
nodes:
  - name: source
    kernel: FileSource
    output_ports: [values]
    options: { path: input.txt }

  - name: scale
    kernel: ScaleKernel
    input_ports: [values]
    output_ports: [scaled]
    options: { factor: 3 }

  - name: sink
    kernel: FileSink
    input_ports: [scaled]
    options: { path: output.txt }
```

Top-level `input_ports` and `output_ports` declare host-driven graphs. The CLI
`run` command rejects them; validate them with `check-config` and execute them
through an SDK.

## Top-level fields

| Field | Purpose |
|---|---|
| `include` | Subgraph library files to merge; paths are relative to the including YAML. |
| `executors` | Named executor definitions. |
| `nodes` | Graph nodes in declaration order. |
| `subgraphs` | Reusable subgraph definitions. |
| `input_ports` | Graph-level inputs for host-driven graphs. |
| `output_ports` | Graph-level outputs for host-driven graphs. |
| `max_queue_size` | Soft queue-depth watermark for graph inputs and internal edges (default `100`); warns without blocking producers. |
| `max_queued_packets` | Global in-flight packet budget applied at graph inputs; `0` (default) means unlimited. |
| `watchdog_ms` | Slow kernel-callback warning threshold in ms (logs after exceeding, does not interrupt); `0` disables it. |
| `buffer_pool_max_bytes` | Buffer allocation pool limit in bytes; `0` disables the pool. |
| `stats` | `off`, `basic` (default), or `full`. Mutually exclusive with `stats_timing`. |
| `stats_timing` | Legacy boolean alias (`false` -> `basic`, `true` -> `full`). Prefer `stats`; setting both is an error. |
| `trace_capacity` | Trace ring capacity. |

## Node fields

Every node declares exactly one of `kernel`, `type`, or `block`.

| Field | Purpose |
|---|---|
| `name` | Unique node name. |
| `kernel` | Registered kernel name. |
| `type` | Subgraph name or built-in `route`; mutually exclusive with `kernel` and `block`. |
| `block` | Inline linear chain of single-input/single-output stages; mutually exclusive with `kernel` and `type`. |
| `input_ports` | Input port specs in declaration order. |
| `output_ports` | Output port specs in declaration order. |
| `executor` | Named executor; empty/omitted uses the implicit default pool. |
| `max_in_flight` | Maximum concurrent `process` calls (`0`/`1` = serial default). |
| `options` | Kernel-specific option value (usually a mapping). |
| `input_policy` | How forward inputs group into processing calls. |
| `input_queues` | Lossless forward input queue capacities (`packets` and per-port `ports`). |
| `back_edges` | Input port names acting as capacity-1 latest-value feedback registers. |
| `sticky_inputs` | Acyclic capacity-1 non-consuming latest-value inputs (`port` or `{ port, require_initial }`). |
| `on_error` | `abort` (default) or `skip` (drop failing packet, advance timestamp bound, count + warn). |
| `rate` | Positive finite Hz limit for **source nodes only** (0 inputs); incompatible with `max_in_flight > 1`. |
| `mode` | `type: route` only: `first` (default) or `all`. |
| `unmatched` | `type: route` only: `drop` (default), `error`, or an output port name. |
| `routes` | `type: route` only: ordered list of routing rules. |

## Edges and ports

Edges are implicit: an upstream `output_ports` entry and a downstream
`input_ports` entry with the same edge name form an edge.

Rules:

- Every referenced input edge needs a producer, and every edge name has exactly
  one producer.
- Graph input names cannot collide with node output names.
- Flat input/output port indices follow YAML declaration order.
- Port specs accept `name`, `TAG:name`, or `TAG:index:name` (colon-delimited,
  non-negative integer index, non-empty edge name). Uppercase tags such as
  `VIDEO:cam0` or `MASK:0:m0` are the common convention.

## Conditional routing (`type: route`)

`type: route` is an engine built-in node (no kernel registration required) with
exactly **one** input port and **at least one** output port:

```yaml
input_ports: [detections]
output_ports: [high, medium, rejected]
nodes:
  - name: confidence_router
    type: route
    input_ports: [detections]
    output_ports: [high, medium, rejected]
    mode: first
    routes:
      - to: high
        when:
          all:
            - { metadata: confidence, op: gte, value: 0.8 }
            - { metadata: category, op: eq, value: person }
      - to: medium
        when:
          any:
            - { metadata: confidence, op: gte, value: 0.5 }
            - not: { timestamp: { op: lt, value: 1000 } }
      - to: rejected
        default: true
```

Rules:

- `mode: first` (default) emits to the first matching rule; `mode: all` emits
  a zero-copy reference-counted clone to every matching rule.
- `unmatched` accepts `drop` (default), `error`, or an output port name. If
  `routes` is empty, `unmatched` cannot be `drop`.
- Each rule targets an output port declared in `output_ports`. Non-default
  rules require `when`; at most one `default: true` rule is allowed, it must
  omit `when`, and it runs only when no conditional rule matches.
- Predicates support `all: [...]`, `any: [...]`, `not: {...}`,
  `timestamp: { op, value }` (integer value; `eq`/`ne`/`gt`/`gte`/`lt`/`lte`),
  and `{ metadata: <key>, op, value? }` (`eq`, `ne`, `gt`, `gte`, `lt`,
  `lte`, `exists` without `value`, and string `contains`). Metadata values are
  `bool`, `i64`, `f64`, or UTF-8 `string`.
- Route fields (`mode`, `unmatched`, `routes`) are rejected on non-route
  nodes. `check-config` also emits static warnings for unreachable `unmatched`,
  shadowed rules, and duplicate emits.

## Inline blocks (`block`)

`block` fuses a linear single-input/single-output chain of registered kernels
into one serial runtime node (`__lmflow.block`):

```yaml
nodes:
  - name: source
    kernel: FileSource
    output_ports: [raw]
    options: { path: input.txt }

  - name: pipeline
    input_ports: [raw]
    output_ports: [scaled]
    block:
      - name: double
        kernel: ScaleKernel
        input_ports: [raw]
        output_ports: [mid]
        options: { factor: 2 }
      - name: triple
        kernel: ScaleKernel
        input_ports: [mid]
        output_ports: [scaled]
        options: { factor: 3 }

  - name: sink
    kernel: FileSink
    input_ports: [scaled]
    options: { path: output.txt }
```

Constraints enforced during preflight:

- Outer node: mutually exclusive with `kernel` and `type`, must have exactly
  one input port and one output port, `max_in_flight <= 1`, and empty/omitted
  `options` (put options on inner stages).
- Inner stages: at least one stage; each stage must declare `kernel` (no
  `type`, no nested `block`), have exactly one input port and one output port
  chained linearly from the outer input to the outer output, and omit all
  scheduling/queue/route/error controls (`executor`, `max_in_flight`,
  `input_policy`, `input_queues`, `back_edges`, `on_error`, `rate`, route
  fields).

## Executors

```yaml
input_ports: [values]
output_ports: [scaled]

executors:
  - name: workers
    type: ThreadPoolExecutor
    num_threads: 4
    affinity: [0, 1, 2, 3]
    priority: 10

nodes:
  - name: scale
    kernel: ScaleKernel
    executor: workers
    input_ports: [values]
    output_ports: [scaled]
    max_in_flight: 2
```

- `"default"` is reserved for the engine's implicit default executor and cannot
  be used as an explicit executor name.
- `ThreadPoolExecutor` (default when `type` is omitted) owns worker threads
  (`num_threads: 0` is treated as `1`). Optional Linux/Android tuning fields:
  `affinity` (CPU core indices) and `priority` (best-effort `SCHED_FIFO`
  `1..=99`, `0` disables).
- `DelegatingExecutor` owns no worker threads and runs ready nodes on the host
  thread. Preflight rejects `num_threads`, `affinity`, or `priority` on a
  `DelegatingExecutor`, rejects source nodes assigned to it, and rejects
  `max_in_flight > 1` on it.
- `max_in_flight > 1` requires a `ThreadPoolExecutor` with more than one
  thread. Safe Rust kernels require `max_in_flight: 1`.
- `rate` applies only to source nodes (0 inputs), must be positive and finite
  (Hz), and rejects `max_in_flight > 1`.

## Input policies and lossless `input_queues`

`input_policy` controls how forward inputs become one processing call:

| Type | Behavior |
|---|---|
| `sync` | Default. Wait for all forward inputs and align by timestamp. |
| `immediate` | Each forward input triggers independently. |
| `fixed_size` | Lossy bounded queue (`capacity >= 1`); drops the oldest packet when full (counted + warned). |
| `sync_set` | Partition all forward inputs into groups (`sets`); any ready group triggers. |
| `batch` | Collect `capacity >= 1` aligned tuples into one call; flush after `max_wait_ms` (if `> 0`) or at stream close. |

Examples:

```yaml
input_policy: { type: fixed_size, capacity: 2 }
```

```yaml
input_policy:
  type: sync_set
  sets: [[left, right], [imu]]
```

```yaml
input_policy: { type: batch, capacity: 8, max_wait_ms: 20 }
```

Lossless per-node / per-port queue capacities use `input_queues`:

```yaml
input_queues:
  packets: 16
  ports:
    fast_stream: { packets: 64 }
    unbounded_stream: { packets: 0 }
```

Rules:

- `packets: 0` means unbounded; `ports.<name>.packets` overrides the node
  default for that input port (`0` overrides back to unbounded).
- `input_queues` provides cooperative lossless backpressure without blocking
  worker threads. It is mutually exclusive with lossy `input_policy: fixed_size`
  and cannot override `back_edges` or `sticky_inputs` ports.
- `sync_set` must partition every driving (non-back-edge, non-sticky) input port exactly once.
- `batch` capacity counts aligned tuples. Optional `max_wait_ms > 0` arms a
  partial-batch flush deadline on the first aligned tuple (never extended by
  later arrivals) and requires `ThreadPoolExecutor` (rejected on `DelegatingExecutor`).
  If a node has a single driving input port with a bounded `input_queues`
  capacity smaller than the batch size, preflight rejects it.
- Feedback ports (`back_edges`) and sticky ports (`sticky_inputs`) are excluded
  from `sync_set`, per-port `input_queues`, timestamp alignment, and termination.

## Includes and subgraphs

```yaml
# lib.yaml
subgraphs:
  Scale:
    nodes:
      - name: scale
        kernel: ScaleKernel
        input_ports: [in]
        output_ports: [out]
        options: { factor: 2 }
    input_ports: [in]
    output_ports: [out]
```

```yaml
include: [lib.yaml]

nodes:
  - name: source
    kernel: FileSource
    output_ports: [values]
    options: { path: input.txt }

  - name: scaled
    type: Scale
    input_ports: [values]
    output_ports: [scaled]

  - name: sink
    kernel: FileSink
    input_ports: [scaled]
    options: { path: output.txt }
```

Rules:

- `include` merges only `subgraphs` from the included file (relative to the
  including file; recursive includes work; repeated includes of the same file
  are deduplicated; duplicate subgraph names are errors).
- Subgraph boundary ports remap by position; expanded internal node and edge
  names are namespaced as `parent/inner`.
- Unknown subgraph names, boundary-count mismatches, and recursive subgraph
  cycles are errors.

## Feedback edges

Use `back_edges` to legalize a feedback cycle (`FeedbackAddKernel` is an
example kernel—confirm availability with `lmflow kernels --json`):

```yaml
nodes:
  - name: acc
    kernel: FeedbackAddKernel
    input_ports: [in, out]
    output_ports: [out]
    back_edges: [out]
```

A feedback input is a capacity-1 latest-value register: it does not trigger
execution, does not participate in timestamp alignment, does not affect
termination, and starts empty until fed back. Every node with `back_edges`
must keep at least one forward input (all-back-edge nodes are rejected at
preflight), and every cycle must be broken by at least one marked back-edge.

## Sticky inputs (multi-rate fusion)

Use `sticky_inputs` to attach a slower or asynchronous context stream (e.g. latest
vision detections or config) to a node driven by another stream without blocking
alignment or consuming the cached value:

```yaml
nodes:
  - name: prompt_builder
    kernel: PromptTemplate
    input_ports: [transcript, scene_objects]
    output_ports: [prompt]
    sticky_inputs:
      - port: scene_objects
        require_initial: false # omit or use bare string `scene_objects`
```

- Capacity 1 overwrite (not counted as a lossy drop); each driving trigger receives
  a zero-copy `Arc` clone of the latest cached packet without emptying the slot.
- Remains acyclic in the DAG (cannot break cycles — use `back_edges` for cycles),
  does not overlap `back_edges`, `sync_set`, or per-port `input_queues`, and the
  node must keep at least one driving input port.
- When `require_initial: true`, driving inputs wait until the sticky slot has
  received its first packet (and error clearly if the sticky stream closes empty
  while driving inputs are waiting).

## Validation checklist

1. Every node has a unique `name` and exactly one of `kernel`, `type`
   (subgraph or `route`), or `block`.
2. Every input edge has exactly one producer, and no graph input collides with
   a node output.
3. No undeclared executor is referenced; `"default"` is not declared;
   `DelegatingExecutor` has no thread options, source nodes, or
   `max_in_flight > 1`.
4. `stats` and legacy `stats_timing` are not both set.
5. Every non-source node has at least one forward input, and no unmarked cycle
   exists.
6. `rate` is set only on source nodes with positive finite Hz and
   `max_in_flight <= 1`.
7. `max_in_flight` is compatible with the executor, kernel, and `block` limit
   (`<= 1`).
8. `input_queues` is not combined with `fixed_size` or `back_edges`, and
   single-input `batch` capacity fits within effective queue capacity.
9. CLI `run` graphs have empty top-level `input_ports` and `output_ports`.
10. `lmflow check-config graph.yaml --json` succeeds and all `diagnostics`
    warnings are resolved or intentional.
