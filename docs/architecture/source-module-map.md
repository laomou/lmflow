# Architecture Baseline: Source-to-Module Map

> Status: initial static source inventory for Phase 0 / #544.
>
> This document maps the current repository to the seven **logical product modules**. It is not a claim that seven separately packaged crates already exist. File paths and API surfaces below are observed in the current source tree; runtime guarantees must be established by the linked tests and CI, not inferred from names or documentation alone.

## 1. Executive summary

LMFlow currently ships as a small set of build/package units whose responsibilities span the seven target modules:

- The pure-Rust `lmflow/core` crate contains the Runtime, graph construction/configuration, diagnostics, and the implementation of the stable C ABI.
- The standalone `lmflow/cli` crate owns command-line orchestration and a native plugin loader.
- Public C headers, C++ facades, Python bindings, and CMake package files collectively form the SDK surface; they are not currently one independently versioned SDK crate.
- Bundled C++ kernels, optional FFmpeg modules, and OpenCV/OpenCL/Vulkan adapters provide plugin/adapter implementations. Heavy integrations are intentionally optional or out-of-tree.
- Flow parsing, include/subgraph expansion, validation, and graph building currently live largely inside the Core crate; there is no separate Flow package.
- Deployment capabilities currently consist of packaging, CLI execution, diagnostics, production guidance, and platform CI. A separate Deploy manager/service layer is not established by this inventory.

**Architecture implication:** preserve the logical boundaries first. Do not split Cargo crates or move directories merely to make the filesystem mirror the product diagram.

## 2. Seven-module source map

| Logical module | Current source of truth | Current status | Boundary observation |
|---|---|---|---|
| Core | `lmflow/core/src/` | Established Runtime implementation | Pure-Rust crate owns graph execution, scheduling, packets, lifecycle, executors, diagnostics, and configuration entry points. |
| ABI | `lmflow/core/src/ffi/`, `lmflow/include/lmflow/flow.h`, `plugin.h` | Established, ABI v6 / Plugin ABI v3 | ABI implementation is hosted inside Core; public C declarations are hand-maintained headers. No separate `lmflow-abi` package is evidenced. |
| SDK | `lmflow/include/lmflow/*.h/*.hpp`, `lmflow/python/`, `cmake/`, Core public Rust API | Established but distributed across build surfaces | C is the ABI; C++ is a header facade; Python uses pybind11; Rust consumers use the crate API. SDK is a logical product boundary, not one directory. |
| CLI | `lmflow/cli/` | Established standalone crate | Owns command parsing, config/graph command orchestration, plugin discovery/loading for CLI processes, and CLI output. |
| Plugins | `lmflow/cpp/kernels/`, `lmflow/cpp/plugins/`, `lmflow/adapters/`, external plugin repos | Established base + optional integrations; ecosystem expanding | Bundled kernels are plugin implementations. OpenCV/OpenCL/Vulkan adapters are optional integration surfaces; ONNX and other heavy runtimes are out-of-tree. |
| Flow | `lmflow/core/src/config.rs`, `expand.rs`, graph build/config diagnostics, CLI validation | Core functionality established; separate module boundary not extracted | Parsing/expansion/validation/build planning must remain a graph-construction concern and must not become a second scheduler/runtime. |
| Deploy | packaging, `cmake/`, `pyproject.toml`, CLI, `docs/production-readiness.md`, CI workflows | Partial / distributed | Packaging and operational diagnostics exist. A standalone long-running deployment manager, service lifecycle abstraction, and unified health/readiness layer are not established here. |

### 2.1 Core

Primary paths:

- `lmflow/core/Cargo.toml`
- `lmflow/core/src/graph.rs` and `lmflow/core/src/graph/`
- `lmflow/core/src/executor.rs` and `lmflow/core/src/executor/`
- `lmflow/core/src/packet.rs`, `context.rs`, `invocation.rs`, `kernel.rs`, `kernel_api.rs`
- `lmflow/core/src/lifecycle.rs`, `runtime.rs`, `status.rs`, `timestamp.rs`
- `lmflow/core/src/diagnostic.rs`, `dot.rs`, `trace.rs`, `metadata.rs`, `buffer_pool.rs`

Observed internal responsibility split:

- Graph construction and execution state: `graph.rs`, `graph/build.rs`, `graph/node.rs`.
- Scheduling, input claiming, polling, admission, and backpressure: `graph/scheduler.rs`, `graph/admission.rs`, `graph/backpressure.rs`, `graph/poller.rs`.
- Lifecycle and reset/shutdown: `graph/lifecycle.rs`, `lifecycle.rs`.
- Executor implementations: `executor.rs`, `executor/thread_pool.rs`, `executor/delegating.rs`, `executor/platform.rs`.
- Packet/buffer and callback context: `packet.rs`, `mat.rs`, `buffer_pool.rs`, `context.rs`, `invocation.rs`.
- Observability: `diagnostic.rs`, `dot.rs`, `trace.rs`, graph introspection modules.

Evidence locations (test files; this inventory does not claim to have run them):

- ABI/layout: `tests/abi_layout.rs`, `tests/c_abi.rs`, `tests/c_abi_v6.rs`.
- Lifecycle/reset/admission: `tests/lifecycle_contract.rs`, `tests/lifecycle_exclusivity.rs`, `tests/reset.rs`, `tests/graph_lifecycle_regressions.rs`.
- Packet/ownership/type contracts: `tests/dispatch_zero_copy.rs`, `tests/packet_drop_reentrant.rs`, `tests/owner_drop_callback.rs`, `tests/type_contracts.rs`.
- Scheduling/backpressure/concurrency: `tests/concurrency.rs`, `tests/internal_backpressure.rs`, `tests/poller_backpressure.rs`, `tests/max_in_flight.rs`.
- Config/Flow: `tests/config_preflight.rs`, `tests/config_diagnostics.rs`, `tests/subgraph.rs`.
- Trace/diagnostics: `tests/trace_chrome.rs`, `tests/node_stats.rs`.

### 2.2 ABI

Primary paths:

- Public Core ABI: `lmflow/include/lmflow/flow.h`.
- Public plugin registration ABI: `lmflow/include/lmflow/plugin.h`.
- C++ plugin helper facade: `lmflow/include/lmflow/plugin.hpp`.
- Rust FFI implementation: `lmflow/core/src/ffi/`.
- C++ layout assertions and consumers: `lmflow/cpp/abi_assert.cc`, `lmflow/cpp/tests/external_c_abi_host.cc`, `shared_c_abi_smoke.cc`, `plugin_api_test.cc`.
- CLI plugin host implementation: `lmflow/cli/src/plugin.rs`.

Current boundary:

- The C ABI is the stable cross-language binary contract.
- The C++ headers are convenience wrappers and helpers, not a separate stable C++ ABI.
- The Rust FFI implementation resides in the Core crate; avoid needlessly routing Rust-internal calls through FFI.
- Core ABI v6 and Plugin ABI v3 are frozen additive-only for the 0.5.x release line, as documented in `docs/kernel-plugins.md` and `CONTRIBUTING.md`.

### 2.3 SDK

Primary paths:

- C and C++ public headers: `lmflow/include/lmflow/flow.h`, `flow.hpp`, `plugin.h`, `plugin.hpp`, `mat.hpp`.
- Python native binding: `lmflow/python/src/bindings.cc`, `python_callback.cc/.h`, `kernel_plugin.cc/.h`.
- Python package facade and typing: `lmflow/python/lmflow/__init__.py`, `__init__.pyi`, `py.typed`.
- Native package integration: `CMakeLists.txt`, `cmake/engine.cmake`, `cmake/install-sdk.cmake`, `cmake/lmflowConfig.cmake.in`.
- Python build/package integration: `lmflow/python/CMakeLists.txt`, `pyproject.toml`.

Current boundary:

- Rust API is the native Rust consumer interface.
- C ABI is the cross-language contract.
- C++ RAII/facade APIs are layered over the C ABI.
- Python uses pybind11 and its own binding/lifetime/GIL integration.
- These SDK surfaces must be versioned and tested against the same ABI contract; do not treat C++ class layout as the ABI.

Evidence locations:

- Native C/C++ SDK consumers: `lmflow/cpp/tests/sdk_consumer/`, `external_c_abi_host.cc`, `flow_hpp_test.cc`, `host_raii_test.cc`.
- Python binding and plugin tests: `lmflow/python/tests/test_lmflow.py`, `test_load_plugin.py`, `test_packet_transfer.py`, `test_python_lifecycle_batch.py`, `test_stub_completeness.py`.

### 2.4 CLI

Primary paths:

- `lmflow/cli/Cargo.toml`
- `lmflow/cli/src/main.rs`
- `lmflow/cli/src/plugin.rs`
- `lmflow/cli/tests/cli_run.rs`, `config_cli.rs`

Current responsibility:

- Exposes user-facing commands such as `run`, `check-config`, `kernels`, and schema/introspection commands.
- Resolves configuration and orchestrates graph construction/execution.
- Discovers and loads native plugins for the CLI process.
- Emits structured output and diagnostic artifacts.

Boundary warning: the CLI plugin loader is a host-side integration. It does not make CLI the owner of Core scheduling or Graph lifecycle semantics.

### 2.5 Plugins and adapters

Primary paths:

- Built-in C++ kernels: `lmflow/cpp/kernels/`.
- Bundled plugin entry points and FFmpeg runtime packaging: `lmflow/cpp/plugins/`.
- Optional adapters: `lmflow/adapters/opencv/`, `opencl/`, `vulkan/`.
- Plugin authoring contract: `docs/kernel-plugins.md`, `lmflow/include/lmflow/plugin.h`, `plugin.hpp`.
- External ecosystem: `laomou/lmflow-plugin-template` (#528), `laomou/lmflow-onnx` (#529).

Current boundary:

- A kernel implementation is not automatically part of Core just because it is built in the monorepo.
- Optional adapters and media/inference integrations must remain outside the default Core dependency graph.
- Heavy inference/domain integrations are intended to be out-of-tree Plugin ABI v3 libraries.
- CLI and Python hosts have loader integration; each host's loading and error semantics must be documented independently where they differ.

Evidence locations:

- Native plugin tests: `lmflow/cpp/tests/plugin_api_test.cc`, `plugin_batch_test.cc`, `plugin_cli_test.cmake`, `python_plugin_loader_test.cc`, `windows_plugin_dependency_test.cmake`.
- Adapter tests live under each adapter's `tests/` directory.
- Plugin guide documents discovery paths, ABI checks, registration staging, and process-lifetime library retention.

### 2.6 Flow

Primary paths:

- `lmflow/core/src/config.rs`
- `lmflow/core/src/expand.rs`
- `lmflow/core/src/graph/build.rs`
- `lmflow/core/src/graph/introspect.rs`
- CLI validation and schema commands in `lmflow/cli/src/main.rs`
- Schema: `docs/lmflow-config.schema.json`

Current status:

- Flow configuration, include/subgraph expansion, preflight validation, graph build, and diagnostics are implemented across Core and CLI.
- The source tree does not show a standalone `lmflow-flow` crate or service.
- The desired module boundary is logical: parse/expand/validate/resolve/plan, then hand a validated graph description to the existing Core graph builder/runtime.
- Do not duplicate Scheduler, Packet queues, backpressure, executor policy, Kernel lifecycle, or runtime error semantics in a future Flow layer.

Evidence locations:

- `lmflow/core/tests/config_preflight.rs`
- `lmflow/core/tests/config_diagnostics.rs`
- `lmflow/core/tests/subgraph.rs`
- `lmflow/cli/tests/config_cli.rs`

### 2.7 Deploy

Current evidence:

- Packaging and SDK install: root `CMakeLists.txt`, `cmake/`, `pyproject.toml`.
- Runtime/CLI operation: `lmflow/cli/src/main.rs`.
- Operational guidance: `docs/production-readiness.md`, `docs/support-tiers.md`, `docs/kernel-plugins.md`.
- Platform/build qualification: `.github/workflows/` (inspect individual workflows when making platform support claims).

Current status:

- Build, packaging, CLI execution, runtime diagnostics, and production recommendations exist.
- This inventory does not identify a standalone Deploy manager, daemon, supervisor API, or unified liveness/readiness service.
- Metrics export is tracked separately in #553; Docker/systemd reference deployment is tracked in #558; host-facing health/readiness contract is tracked in #559.
- Keep Deploy as host/deployment integration. Do not introduce a distributed control plane or move service-management dependencies into Core.

## 3. Logical dependency direction

The following is the intended **logical** dependency direction, not a claim that every edge is already represented by a separate package:

```text
                   Host Application
                   /      |       \
                 SDK     CLI     Deploy
                  |       |         |
                  +-------+---------+
                          |
                    Flow / Plan
                          |
                         Core
                          |
                         ABI
                          |
                 External Plugin ABI
                          |
                   Plugin Implementations

Optional adapters integrate through SDK / ABI seams.
```

More precise rules:

1. Core owns execution semantics and must not depend on CLI, Deploy, or concrete business plugins.
2. ABI defines the stable language-neutral boundary; it must not depend on plugin implementations.
3. SDK layers language-specific ergonomics over Rust APIs and/or the C ABI; it must not redefine binary ownership or lifecycle rules.
4. CLI is a host and orchestration surface; it may call Core and plugin-loading facilities but must not become a second Runtime.
5. Plugins implement Kernel contracts through SDK/ABI; Core must not acquire hard dependencies on optional plugin frameworks.
6. Flow prepares and validates graph descriptions; it must delegate execution to Core.
7. Deploy supervises/configures hosts and exports operational state; it must not duplicate graph scheduling or lifecycle.

## 4. Cross-cutting ownership and boundary hotspots

| Hotspot | Current location(s) | Why it crosses a logical boundary | Guardrail |
|---|---|---|---|
| FFI implementation | `core/src/ffi/` + public `flow.h` | ABI implementation is compiled as part of Core | Keep ABI contract stable and headers/layout tests synchronized. |
| Plugin loading | `cli/src/plugin.rs`, Python `kernel_plugin.cc` | Loader is host integration, plugin ABI is shared | Keep host discovery policy separate from Core execution; retain DSO while callbacks can be used. |
| Config and graph planning | `core/src/config.rs`, `expand.rs`, `graph/build.rs`, CLI | Flow is logically distinct but physically embedded in Core/CLI | Keep build-time transformation separate from runtime scheduling; no second execution engine. |
| SDK packaging | `include/`, `python/`, `cmake/`, `pyproject.toml` | One logical SDK spans multiple languages/build systems | Maintain cross-language conformance tests and a single ABI authority. |
| Bundled kernels | `cpp/kernels/`, `cpp/plugins/` | Plugin code ships in the main repo/build | Bundled does not mean Core dependency; optional frameworks remain optional. |
| Operational diagnostics | Core stats/trace + CLI export + docs | Deploy consumes observability produced by Core/CLI | Keep hot-path instrumentation bounded and avoid adding service concerns to Core. |

## 5. Historical constraints to carry forward

The authoritative design record is `docs/design.md`. This map specifically preserves, and does not supersede, these decisions:

- ADR 1 / 13: C ABI is the stable cross-language ABI; C++ facades are convenience layers.
- ADR 4 / 5: Cargo-led Rust build; Python binding uses pybind11.
- ADR 6–9: Core treats payloads opaquely; language-neutral built-in data/Buffer contracts; Python kernels do not pass arbitrary Python objects as cross-language packets.
- ADR 10: Packet CoW and explicit ownership transfer.
- ADR 11 / 20: internal-edge producer backpressure is not introduced naively; global watermarks and graph-input backpressure are coordinated.
- ADR 14: OpenCV remains optional and outside Core/default SDK dependencies.
- ADR 16: default thread-pool execution and explicit DelegatingExecutor semantics are preserved.
- ADR 19 / 21: input policies and runtime diagnostics are Runtime semantics, not duplicated by Flow/Deploy.
- ADR 39: reset reuses instances subject to Run Admission and lifecycle rules.
- ADR 42–45: type contracts, external Buffer descriptor validation, and zero-copy ownership contracts require strict validation.
- Core ABI v6 / Plugin ABI v3 remain additive-only during 0.5.x.

The list is a navigation aid. Before changing any contract, read the full ADR text and its current implementation/tests; this map is not a substitute for that review.

## 6. Evidence and verification status

This document is a **static source inventory** based on the current default-branch tree, selected source files, design documentation, and test-file inventory.

It does not claim that the author of this document ran the Rust, C/C++, Python, sanitizer, hardware, or packaging test suites. A test file's existence is evidence of intended coverage, not proof that a test passed on every target.

For claims about CI or platform qualification, link the exact workflow run and job. For runtime behavior, link the test case and the relevant implementation path. For API compatibility, use the ABI headers, layout tests, external consumer fixtures, and release policy together.

## 7. Follow-up mapping

- #545 should turn this inventory into explicit ownership, public interface, and dependency rules.
- #546 should produce the complete ADR/ABI/ownership/lifecycle guardrail index and compatibility matrix.
- #547 should turn the verified rules into a PR/design conformance checklist.
- #557 owns plugin provenance/trust policy.
- #553, #558, and #559 own the currently identified Deploy integration gaps.

## 8. Exit criteria for this mapping task

- [x] All seven logical modules have a current source mapping.
- [x] Major production source areas, public headers, language bindings, adapters, and build/package surfaces are identified.
- [x] Representative test locations are linked by path.
- [x] Cross-boundary areas and ambiguous ownership are called out.
- [x] Logical architecture is distinguished from physical crate/package layout.
- [x] Static inventory is explicitly distinguished from executed verification.
- [ ] Maintainers verify this mapping against the complete tree and update it when source ownership changes.
