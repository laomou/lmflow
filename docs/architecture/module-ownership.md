# Architecture Boundaries: Module Ownership and Dependency Direction

> Status: proposed logical ownership model for Phase 0 / #545.
>
> This document defines responsibility boundaries over the current repository layout. It does not claim that each logical module is a separate crate, library, or deployable process. The existing Rust Core remains the only Runtime implementation. No source moves or crate extraction are implied.

## 1. Architectural rules

1. **One Runtime:** Core is the sole owner of graph execution, scheduling, packet queues, executor policy, backpressure, and kernel lifecycle.
2. **One stable binary boundary:** the hand-maintained C ABI is the only stable cross-language ABI. C++ wrappers and Python bindings are SDK layers, not alternate ABIs.
3. **Hosts own loading:** plugin discovery, loading, registration orchestration, and DSO lifetime belong to the host/Plugin Loader, not Core scheduling.
4. **Flow plans; Core executes:** Flow may parse, expand, validate, resolve, and prepare graph plans. It must hand execution to Core and must not implement a second scheduler or lifecycle.
5. **Deploy supervises; Core runs:** deployment integration owns process/service orchestration and operational integration. It must not duplicate graph scheduling, cancellation, or kernel lifecycle.
6. **Plugins implement contracts:** plugins depend on SDK/ABI contracts. Core must not depend on concrete business plugins or optional ML/media frameworks.
7. **Logical boundaries precede physical extraction:** keep the existing crate/build topology until independent ownership, interfaces, tests, and release/versioning needs justify extraction.
8. **ADR precedence:** existing decisions in `docs/design.md` remain authoritative unless a separately reviewed decision explicitly supersedes them. See `docs/architecture/contract-guardrails.md`.

## 2. Seven-module responsibility and ownership matrix

| Module | Owns | Public interface / contract | Explicitly does not own | Current implementation |
|---|---|---|---|---|
| **Core** | Graph/runtime state; scheduler; queues/edges; Packet and Buffer runtime ownership; executors; backpressure; Kernel instances and lifecycle; runtime errors; stats/trace/diagnostics. | Rust crate API (`lmflow`); internal Rust modules; Runtime semantics exposed through stable C ABI. | CLI argument parsing; plugin directory discovery; concrete plugin implementations; service supervision; deployment policy; a second Flow engine. | `lmflow/core/src/`, `lmflow/core/Cargo.toml`. |
| **ABI** | Definition of the language-neutral binary contract: exported C symbols, C-layout types, enum values, version checks, callback signatures, ownership and error semantics. Core owns the implementation of Core ABI functions. | `lmflow/include/lmflow/flow.h` (Core ABI v6), `plugin.h` (Plugin ABI v3); ABI version exports and documented calling/ownership rules. | C++ templates/RAII; Python objects; plugin business logic; scheduler internals; a separate Rust-internal call path. | Headers under `lmflow/include/lmflow/`; implementation under `lmflow/core/src/ffi/`; assertions in `lmflow/cpp/abi_assert.cc`. |
| **SDK** | Language-specific developer ergonomics, wrappers, packaging metadata, type stubs, helpers, consumer examples, and language binding lifetimes. | Rust public crate API; C ABI; C++17 header facade (`flow.hpp`, `plugin.hpp`, `mat.hpp`); pybind11 extension and Python package API. | A new binary ABI; Runtime scheduling; plugin discovery policy shared by all hosts; heavy ML/media runtime dependencies in Core. | `lmflow/include/lmflow/`, `lmflow/python/`, `cmake/`, `pyproject.toml`, Core public Rust API. |
| **CLI** | CLI process, commands, argument/config handling, command output/exit codes, host-level graph orchestration, signal integration, CLI plugin discovery/loading and process-lifetime DSO ownership. | `lmflow` executable commands (`run`, `check-config`, `kernels`, schema/introspection commands); CLI output and exit behavior. | Core scheduling internals; a second Graph lifecycle; ABI definition; plugin kernel implementation; deployment control plane. | `lmflow/cli/src/main.rs`, `lmflow/cli/src/plugin.rs`, `lmflow/cli/Cargo.toml`. |
| **Plugins** | Kernel implementations, plugin-owned model/device/media resources, plugin-specific options/contracts, optional adapters, and plugin build/test assets. | Plugin ABI v3 registration exports and Core ABI v6 packet/kernel contracts; SDK authoring helpers. | Runtime graph scheduling; Core queue/backpressure implementation; ownership of host registry internals; assumption that a loaded DSO can be unloaded while callbacks remain registered. | `lmflow/cpp/kernels/`, `lmflow/cpp/plugins/`, `lmflow/adapters/`, external plugin repositories. |
| **Flow** | Workflow configuration syntax/schema; include/subgraph expansion; static validation/preflight; kernel/port/type resolution; graph-plan diagnostics and serialization. | YAML/config schema; CLI `check-config` and schema/introspection surfaces; validated graph description passed to Core graph construction. | Packet queues; timestamp scheduler; runtime backpressure; executor management; Kernel lifecycle; a second runtime; programmatic graph-builder API absent an ADR change. | Currently distributed across `lmflow/core/src/config.rs`, `expand.rs`, `graph/build.rs`, introspection and CLI validation. No separate `lmflow-flow` crate is evidenced. |
| **Deploy** | Packaging/install/deployment examples; host process/service supervision; environment/configuration; health/readiness integration; metrics/log/trace export and operational runbooks. | Native SDK and CLI packages; documented deployment contract; host-facing health/readiness and telemetry interfaces as they are defined. | Graph scheduling; Packet ownership; Kernel lifecycle; plugin ABI; distributed control plane unless separately approved. | Root CMake/package metadata, `cmake/`, `pyproject.toml`, CLI, `docs/production-readiness.md`, CI. No standalone Deploy manager/service is established by the current tree. |

### 2.1 Plugin Loader is a host capability, not an eighth product module

The Plugin Loader is a cross-cutting host-side capability:

- CLI loader: `lmflow/cli/src/plugin.rs`.
- Python loader facade: `lmflow.load_plugin(path)` and `lmflow/python/src/kernel_plugin.cc`.
- Shared contract: `lmflow/include/lmflow/plugin.h`, `docs/kernel-plugins.md`.

The host owns discovery, ABI preflight, registration staging/publication, loaded-library handles, and the lifetime guarantee that registered code remains resident. Core owns the runtime's kernel registry and invocation semantics, but does not own filesystem discovery or DSO policy. Plugin registration callbacks are call-scoped; registered vtable/factory code must outlive every possible invocation and destruction. Current CLI/Python policy retains loaded DSOs for process lifetime; this is not a general unload API.

## 3. Logical dependency direction

The arrows below describe allowed logical dependencies, not a claim that the current build is physically split into these modules.

```text
                     Application / Host
                      |       |       |
                      v       v       v
                    Deploy   CLI      SDK
                              |        |
                              |        v
                              |       ABI <------------------- Plugins
                              |        ^                         |
                              v        |                         |
                            Flow -----+                         |
                              |                                  |
                              v                                  |
                             Core <------------------------------+
                              |
                              +---- implements Core ABI

Plugin Loader is hosted by CLI and language SDK hosts.
Deploy consumes host/CLI operation and Core-produced diagnostics;
it does not own or reimplement Runtime semantics.
```

Allowed logical edges:

| Consumer | May depend on | Reason |
|---|---|---|
| Core | Rust standard/library dependencies and its own internal modules | Core is the bottom-level Runtime owner. |
| ABI implementation | Core implementation (ABI functions are implemented by Core) | ABI is the stable boundary over Core; not a second runtime. |
| SDK | Core Rust API and/or C ABI, plus language binding toolchains | Language-specific ergonomic layer. |
| Plugins | SDK and the published ABI contracts | Plugins implement Kernel and packet contracts. |
| Flow | Core graph-construction interface and config/schema libraries | Flow produces a validated graph description for Core. |
| CLI | Core Rust API, Flow facilities, SDK/Plugin ABI host facilities | CLI is a process host and orchestrator. |
| Deploy | CLI/SDK packages and host-facing operational interfaces | Deploy configures and supervises hosts. |

Important distinction: **Core implements ABI**, while SDKs and plugins consume ABI. This is not a reason for Rust code inside Core to call its own exported C ABI. Internal Rust callers should use Rust APIs directly.

## 4. Forbidden dependencies and cycles

The following are architectural violations unless a new ADR explicitly authorizes a narrowly scoped exception:

- Core -> CLI, Deploy, deployment supervisor, concrete plugin, or business-domain package.
- Core -> ONNX Runtime, PyTorch, TensorRT, OpenCV, FFmpeg, CUDA, OpenCL, Vulkan, or another optional heavy integration as a default dependency.
- Core -> C ABI -> Core for ordinary internal Rust calls (unnecessary FFI round-trip).
- Core -> Flow as a separately stateful runtime; graph construction may consume Flow output, but runtime semantics stay in Core.
- Flow -> scheduler/queue/backpressure/executor/lifecycle implementation, or Flow -> another execution engine.
- Deploy -> direct ownership of Graph internals, Packet queues, cancellation state, or Kernel lifecycle.
- Plugin -> private Core Rust internals or assumptions about undocumented struct layouts; plugins use published SDK/ABI contracts.
- ABI -> concrete plugin implementations or language-specific object models.
- SDK -> a new competing binary ABI (for example, C++ class layout as a cross-DSO guarantee).
- CLI Plugin Loader -> Core scheduling or a second registry/lifecycle implementation.
- Any reverse dependency that creates a cycle among Core, ABI, SDK, Flow, CLI, Plugins, and Deploy.

Optional adapters may depend on external frameworks and SDK/ABI seams, but those dependencies must remain opt-in and outside the default Core dependency graph.

## 5. Public interfaces and ownership of state

| Concern | Authoritative owner | Boundary rule |
|---|---|---|
| Graph execution, worker scheduling, queues, timestamp ordering | Core | Only Core changes runtime execution state. |
| Packet refcounts, CoW, payload drop, adopted Buffer release | Core, with caller/plugin-supplied owner callbacks | Ownership transfer must be explicit; callback thread/lifetime rules are part of the contract. |
| Stable binary layouts, symbols, status values, ABI versions | ABI contract; implemented by Core | Header and Rust/C++ layout assertions change together; 0.5.x stays additive-only. |
| C++ RAII and Python wrapper object lifetimes | SDK language binding | Wrapper lifetime must map to Core/ABI ownership; wrappers do not redefine ABI. |
| Kernel implementation state, model/device handles | Plugin implementation | Plugin releases its own resources through lifecycle callbacks; host retains DSO code while callbacks can execute. |
| Plugin search paths and loaded library handles | Host Plugin Loader (CLI/Python host) | Never move filesystem scanning or DSO lifetime policy into Core. |
| Parsed config, include graph, subgraph expansion, validation result | Flow/build-time config layer | Build-time artifacts are handed to Core; no runtime queue/scheduler ownership. |
| Process arguments, signal handling, exit code, CLI JSON/text output | CLI | Translate host events into Core operations; do not duplicate runtime transitions. |
| Service restart policy, deployment environment, probes, external telemetry sink | Deploy/host integration | Use public host-facing diagnostics; do not mutate Core internals. |
| Node stats, trace, watchdog observations | Core produces; CLI/Deploy consume/export | Keep hot-path cost and semantics in Core; exporters are host concerns. |

### 5.1 Error and cancellation flow

- **Core:** owns runtime error state, terminal reason, cooperative graph cancellation, and cleanup report.
- **ABI:** maps Core outcomes to documented C status/error APIs; no exception or panic crosses FFI.
- **SDK:** maps errors into idiomatic Rust/C++/Python surfaces without changing Core semantics.
- **Plugin:** returns callback status/errors through the Kernel/Plugin contract; must not throw across C callbacks.
- **CLI:** maps config/load/runtime failures to stable command output and exit status; OS signals request Core cancellation.
- **Deploy:** observes process health/readiness and may restart a host according to deployment policy; it does not preempt an in-flight Kernel callback.

### 5.2 Observability flow

Core owns the meaning and collection of runtime stats, trace events, watchdog state, queue/watermark state, and cleanup diagnostics. CLI formats or exports them. Deploy forwards/aggregates them into host telemetry and health checks. An exporter must not add unbounded work or blocking I/O to Core's hot path.

## 6. Logical boundaries vs current build/package topology

Current physical layout is intentionally less granular than the product model:

- `lmflow/core` is a pure-Rust crate and produces `lib` + `staticlib`; it contains Runtime, graph construction/config, and the Core C ABI implementation.
- `lmflow/cli` is a separate Rust binary crate and depends on Core.
- Root CMake orchestrates Cargo Core, C++ kernel/plugin builds, optional adapters, SDK install, and optional Python build.
- Python distribution uses scikit-build-core/CMake and pybind11; its package name is `pylmflow`, import package is `lmflow`.
- Public C/C++ headers, Python bindings, Rust API, CMake targets, and packaging collectively form SDK surfaces.
- Flow has no separate crate; parsing/expansion/build planning is distributed across Core and CLI.
- Deploy has no standalone manager/service; deployment assets and operational responsibilities are distributed across packaging, CLI, docs, CI, and planned host integrations.

Therefore, the intended dependency graph is a **logical contract**, not a build graph. Cargo/CMake build edges may reflect implementation convenience and must not be mistaken for permission to reverse logical ownership. In particular, the CLI depending on Core is expected; Core depending on CLI is not.

## 7. Current boundary ambiguities and decisions required before extraction

| Ambiguity | Current state | Required decision before physical extraction |
|---|---|---|
| Flow embedded in Core | Config parsing, expansion, preflight and graph building live in Core/CLI. | Define stable plan/input types and error parity; prove no runtime semantics move out of Core. |
| ABI implementation inside Core | `core/src/ffi` implements the hand-maintained C headers. | Keep version authority and layout tests synchronized; only extract if it does not create a competing ABI or Rust-internal FFI calls. |
| SDK spans languages/build systems | C ABI, C++ facade, Python bindings, Rust crate API and CMake package. | Define release/version compatibility matrix and installed-consumer test ownership. |
| Plugin Loader duplicated across hosts | CLI and Python have host-specific loader code. | Define shared policy invariants (preflight, staging, retention) while preserving platform/host-specific differences. |
| Deploy is distributed | Packaging, CLI operation, metrics export, health/readiness and reference deployment are separate concerns. | Define host-facing health/telemetry contracts before adding a daemon or supervisor. |
| Bundled plugins live in monorepo | C++ kernels and optional FFmpeg/adapters are built alongside Core/SDK. | Preserve optionality and plugin boundary; monorepo location must not imply Core dependency. |

## 8. Follow-up rules

- A physical crate split requires a separate proposal with measurable ownership/build/release benefits, public interface definitions, dependency proof, and migration plan.
- Any required code change discovered while implementing this model must be filed as a separate issue with source evidence and tests; do not smuggle it into this documentation task.
- Any proposed exception to a forbidden dependency must name the ADR being amended, explain the runtime/ABI impact, and include a regression test.
- Phase 0 conformance checks should use this document together with `contract-guardrails.md` and `source-module-map.md`.

## 9. Exit criteria

- [x] Responsibility, non-responsibility, public interface, state ownership, and current source location are defined for all seven logical modules.
- [x] Allowed dependency directions are listed.
- [x] Forbidden dependencies and cycles are explicit.
- [x] Rust-internal APIs are distinguished from the stable C ABI.
- [x] Flow and Deploy are explicitly prevented from duplicating Core runtime semantics.
- [x] Logical architecture is distinguished from Cargo/CMake/package topology.
- [x] Existing ADR and current source layout are used as constraints.
- [ ] Maintainers validate and approve these boundaries before any physical extraction.
