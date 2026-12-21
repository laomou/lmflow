# Architecture Guardrails: ADR, ABI, Ownership, and Lifecycle

> Status: consolidated navigation index for Phase 0 / #546.
>
> Authority order: the current public C headers and the normative sections of `docs/design.md` define the intended contract; implementation and tests provide corroborating evidence. This document indexes those sources and does not replace them. A test file's existence is not evidence that it passed in this audit.

## 1. Scope and reading rules

This index is based on the current `main` source tree at audit time and the complete ADR table in `docs/design.md` (45 numbered decisions). All ADRs are indexed below, including build, performance, and format decisions that are not all ABI rules. No ADR is declared superseded here: if an ADR conflicts with current implementation, the conflict must be recorded and resolved explicitly rather than silently rewriting history.

For a contract change, review in this order:

1. The exact ADR row and its surrounding normative section in `docs/design.md`.
2. The public declarations in `lmflow/include/lmflow/flow.h` and `plugin.h`.
3. The corresponding Rust FFI/runtime or host-loader implementation.
4. The named regression, ABI-layout, external-consumer, and platform tests.
5. `docs/kernel-plugins.md`, `CONTRIBUTING.md`, and the release/compatibility policy.

Labels used below:

- **Documented**: explicitly promised by design docs or public headers.
- **Implementation evidence**: current source implements the behavior; this is not by itself a public promise.
- **Test evidence**: a named fixture/regression exists; passing status must be obtained from CI or a local run.
- **Unverified**: not proven by this static inventory or not covered by a named test.

## 2. Complete ADR index

The authoritative source is `docs/design.md`, §1 “决策记录(ADR)”. The ADR numbering in that table is not in numeric order; the index below normalizes it without changing the original numbers.

| ADR | Decision indexed from the source record | Main guardrail / area |
|---:|---|---|
| 1 | Expose only the C ABI; do not make C++ classes the ABI. | C ABI is the stable cross-language binary boundary. |
| 2 | Implement the engine in Rust; author kernels in C++/Python. | Keep runtime implementation and kernel language boundary distinct. |
| 3 | Deliver execution-model phase B first. | Historical implementation sequencing; not a new runtime contract. |
| 4 | Cargo leads the Rust build; Python is the deliberate CMake exception. | Build and packaging boundary. |
| 5 | Use pybind11 for Python bindings, not PyO3. | Python binding implementation and NumPy/OpenCV interop. |
| 6 | The engine does not interpret payloads; it moves references. | Payload opacity in Core. |
| 7 | Built-in data types exist for cross-language exchange and have no special engine semantics. | Language-neutral data contract. |
| 8 | One N-dimensional `LMFlowBuffer` descriptor represents image/tensor/audio buffers. | Buffer layout and interop. |
| 9 | Python kernels send and receive only built-in language-neutral types. | No arbitrary `PyObject` in cross-language packets; avoid GIL-in-drop hazards. |
| 10 | Use CoW (`take_input` + `make_mutable`) for copy avoidance. | Packet sharing, mutation, and ownership. |
| 11 | Apply producer backpressure only at graph input ports; do not naively backpressure internal edges. | Avoid deadlock in fan-out/fan-in DAGs. |
| 12 | Hand-maintained `flow.h` is authoritative; enforce layout parity with tests, not cbindgen. | ABI header/layout discipline. |
| 13 | Keep `flow.hpp` as a C++ convenience layer, not as ABI. | C++ facade compatibility boundary. |
| 14 | OpenCV stays outside Core and the default SDK as an optional adapter. | Optional heavy dependencies. |
| 15 | Reserve `LMFlowBuffer.flags/device/reserved` fields for forward evolution. | ABI layout and reserved-field validation. |
| 16 | Use the default thread pool; host-thread execution requires explicit `DelegatingExecutor`. | Executor/thread-affinity semantics. |
| 17 | Flattened port indices follow YAML declaration order. | Config and port-addressing semantics. |
| 18 | Use side packets for constant inputs such as initialized models. | Kernel input/data model. |
| 19 | Input policy is node-level and pluggable (`sync`, `immediate`, `fixed_size`, `sync_set`). | Scheduling and input semantics. |
| 20 | Use global watermarks as a safety bound, converting excess pressure to graph-input backpressure. | Memory bounds without internal-edge deadlocks. |
| 21 | Provide node-level statistics/watchdog observability, but no preemptive interruption. | Diagnostics and cancellation boundary. |
| 22 | Derive `type_id` using FNV-1a over the type name, not implementation-defined `typeid().hash_code()`. | Cross-DSO type identity; cross-toolchain names need explicit stable naming. |
| 23 | Enforce timestamp monotonicity at graph inputs; internal-edge checks are debug-only. | Timestamp correctness vs hot-path cost. |
| 24 | Do not add stream headers; use side packets instead. | Stream model/lifecycle simplicity. |
| 25 | Do not add a programmatic graph-builder API pre-emptively; hosts generate YAML. | Single graph-description source of truth. |
| 26 | Do not enable `LMFLOW_TYPE_HOST_OBJECT`; reject it explicitly. | No host-language object packets; use BUFFER or STR/JSON. |
| 27 | Subgraphs are build-time expansion only and do not enter the ABI/runtime scheduler. | Flow expansion boundary. |
| 28 | `max_in_flight > 1` uses context pools and ordered flush/reordering. | Parallel execution must preserve timestamp order. |
| 29 | `max_in_flight > 1` requires an executor with more than one worker. | Executor capacity validation. |
| 30 | Claim inputs by popping them at claim time (`pop-at-claim`). | Atomic timestamp selection and packet ownership under parallel claims. |
| 31 | Node statistics use atomics, not mutexes. | Hot-path contention and callback lock discipline. |
| 32 | Use `Relaxed` for pure counters and retain `SeqCst` for synchronization flags. | Memory ordering; do not weaken synchronization casually. |
| 33 | `notify_activity` wakes only when waiters exist, while retaining generation updates under the same lock. | Lost-wakeup prevention and wakeup cost. |
| 34 | Statistics are tiered (`off/basic/full`); watchdog/trace force `full`. | Runtime diagnostics cost and configuration semantics. |
| 35 | With `max_in_flight == 1`, skip ordered-reorder buffering and reuse staging storage. | Validated single-flight optimization. |
| 36 | `try_claim` acquires each input queue lock once. | Scheduler lock-order/performance invariant. |
| 37 | Per-node `on_error: abort / skip`, default `abort`; skip is counted/logged and advances downstream boundaries. | Per-packet errors differ from startup and cleanup failures. |
| 38 | Source `rate: N` uses executor delayed scheduling, not worker-thread sleep. | Rate pacing and bounded thread usage. |
| 39 | `reset` reuses initialized kernel instances and is guarded by quiescence and Run Admission. | Lifecycle generations and reset exclusivity. |
| 40 | Implement F16 conversion in software for portable, deterministic IEEE behavior. | Cross-compiler/architecture numerical behavior. |
| 41 | Multi-input `batch` capacity counts aligned tuples, not independent per-port counts. | Avoid silent cross-input frame misalignment. |
| 42 | Validate concrete type contracts at build time, ANY at runtime, and validate kernel outputs before dispatch. | Type-contract enforcement at every output path. |
| 43 | Custom type identity is `(stable name, size, align)`, with `type_id == lmflow_type_id(name)`. | Cross-language type descriptor registration. |
| 44 | Validate external `LMFlowBuffer` descriptors before dereference; this ABI version accepts CPU memory only. | Bounds/stride/dtype/device/reserved validation. |
| 45 | External CPU buffers may transfer ownership zero-copy; release callbacks are bound to `user_data`, not the data pointer. | Buffer lifetime, alignment, CoW, and arbitrary-thread release callback. |

## 3. Core ABI and Plugin ABI compatibility matrix

### 3.1 Current release policy

| Surface | Current version | 0.5.x policy | Evidence / rejection behavior |
|---|---:|---|---|
| Core C ABI (`flow.h`) | **6** | Additive-only; do not change existing layouts, enum values, signatures, or exported symbol semantics. Breaking layout/symbol changes require a Core ABI major bump and coordinated rebuild. | `LMFLOW_ABI_VERSION`, `lmflow_abi_version()`; Rust/C layout tests and C++ `static_assert`. |
| Kernel Plugin C ABI (`plugin.h`) | **3** | Additive-only for 0.5.x. It is versioned independently from Core ABI. | `LMFLOW_KERNEL_PLUGIN_ABI_VERSION`; plugin entry-point version exports and API `struct_size`. |
| Supported pair | **Core 6 + Plugin 3** | Only currently documented/supported pair. | Loaders reject missing or non-exact plugin ABI/core ABI markers before invoking registration. |

Do not infer compatibility from numeric proximity or from one version matching. Plugin ABI 3 and Core ABI 6 are independent identifiers. This audit found no documented support promise for Core ABI 5/7 with Plugin ABI 3, or Core ABI 6 with another Plugin ABI major; treat all such combinations as unsupported unless a later compatibility matrix explicitly says otherwise.

### 3.2 Required plugin entry points and host checks

A plugin must export:

- `lmflow_kernel_plugin_abi_version()`
- `lmflow_kernel_plugin_core_abi_version()`
- `lmflow_kernel_plugin_register(const LMFlowKernelPluginApi*)`

The host checks the plugin ABI version and required Core ABI version before resolving/calling the registration entry point. During registration, the host API also supplies a `core_abi_version` marker function; the plugin helper requires it to match Core ABI 6. The host validates API structure size and version. Missing entry points, version mismatch, malformed API, duplicate names, invalid type descriptors, or registration failure must fail closed; they must not publish a partially validated registry batch.

Registration callback rules:

- Kernel/type registration callbacks are synchronous and valid only during the registration entry-point call, on that calling thread.
- A plugin must submit its registration batch before returning.
- The optional diagnostic callback's message is copied by the host during the call; the plugin must not assume the host retains the input string pointer.
- The C++ helper may later register a type descriptor through the ordinary Core C ABI when a contract or packet first uses that type. This is distinct from calling the plugin registration callback outside its permitted window.

### 3.3 Compatibility change procedure

For any proposed ABI change:

1. Classify it as additive, behavioral, or breaking for both Core ABI and Plugin ABI independently.
2. Check every public struct size/alignment/offset, enum value, function signature, callback contract, and exported symbol.
3. Update the authoritative hand-maintained header and Rust/C++ layout assertions together.
4. Add an external C consumer/plugin fixture that proves the intended compatibility or rejection.
5. If an existing binary contract changes, do not backport it as a 0.5.x additive change. Propose a versioned migration and update the compatibility matrix first.

## 4. Ownership, packet, and buffer guardrails

### 4.1 Packet ownership

**Documented contract (ADR 6–10, 42–45; `docs/design.md` §§3–4, 9):**

- Core treats payloads as opaque; it may retain/release references and enforce declared type identity, but does not interpret arbitrary payload bytes.
- A packet returned by the built-in constructors owns one reference. Sending/emitting transfers that reference to the graph; if not submitted, the caller must drop it.
- Custom payloads carry an owner/drop callback. Drop callbacks may run on engine worker threads; they must be thread-safe and must not assume a specific thread.
- CoW allows unique writable ownership to mutate in place; shared ownership must detach before mutation. Fan-out must not let one consumer's mutation corrupt another consumer's view.
- Destruction/release callbacks must not run while holding scheduler/queue locks if re-entry can acquire those locks.

**Implementation/test pointers:**

- `lmflow/core/src/packet.rs`, `buffer_pool.rs`, `graph/scheduler.rs`, `graph/backpressure.rs`.
- `lmflow/core/tests/dispatch_zero_copy.rs`, `packet_drop_reentrant.rs`, `owner_drop_callback.rs`, `c_abi_v6.rs`.
- `lmflow/core/tests/abi_layout.rs`; C++ ABI assertions in `lmflow/cpp/abi_assert.cc`.

### 4.2 External LMFlowBuffer

- `LMFlowBuffer` is a C-layout descriptor; strides are byte strides and may describe non-contiguous/negative-stride CPU views where supported by the descriptor validator.
- Validate `ndim`, dtype, shape/stride arithmetic, data pointer, flags, device, reserved fields, and alignment before dereference.
- This ABI generation accepts CPU memory only. A non-CPU device or unknown/reserved flag is not a hint to reinterpret the pointer; reject it.
- `lmflow_packet_from_buffer` is the copying/import path.
- `lmflow_packet_adopt_buffer` is the explicit ownership-transfer path. The final packet reference invokes `release_fn(user_data)`; `user_data` is the owner token and is deliberately independent of `data`.
- A failed adoption validation must not transfer ownership. Release callbacks may run on any worker thread.
- READONLY or shared data must detach before mutable access; writable uniquely owned adopted storage may be reused with its original strides.

**Evidence:** `flow.h` declarations/comments; `lmflow/core/src/ffi/`; `lmflow/core/tests/owner_drop_callback.rs`, `c_abi_v6.rs`, and the ABI/layout tests. Exact negative-stride, overflow, alignment, and release-callback threading coverage should be checked in the corresponding test cases before changing this contract.

### 4.3 Type descriptors

- Built-in IDs 0..15 are reserved; HOST_OBJECT (7) is explicitly rejected.
- Custom type descriptors bind stable name, ID, size, and alignment; the ID must be derived from the stable name.
- Conflicting duplicate registrations must fail; identical repeats may be idempotent.
- Fixed-layout foreign payload size contributes to the byte watermark only as a shallow object size; nested allocations are not measured automatically.

**Evidence:** `flow.h`, `lmflow/core/src/packet.rs`, `lmflow/core/src/ffi/`, `lmflow/core/tests/type_contracts.rs`, `abi_layout.rs`, `cpp/abi_assert.cc`.

## 5. Plugin registration, DSO lifetime, and trust boundary

### 5.1 Current host behavior

**Implementation evidence (not a universal guarantee for arbitrary third-party hosts):**

- CLI discovery is non-recursive, deterministic, canonical-path deduplicated, and uses the executable-adjacent `kernels/` directory plus `LMFLOW_KERNEL_PATH`; it does not search the current working directory.
- The CLI process-wide PluginManager retains opened library handles. The source explicitly retains a library immediately because constructors/ABI probes may register callbacks and later failures must not unload code that may already be referenced.
- Registration is staged and validated before publication; the plugin guide documents whole-discovery batch publication and failure without partial registry mutation.
- There is no CLI unload API; handles remain resident until process exit.
- Python `lmflow.load_plugin(path)` is documented as idempotent by canonical path, atomically rolling back registry changes on load failure, and retaining loaded DSO handles for process lifetime.
- A lower-level host that calls the batch registration C API directly must keep the DSO and factory storage alive for as long as registered callbacks/kernels can be used. The Core registry copies descriptors/function pointers, not executable code.

### 5.2 Registration callback lifetime

The plugin registration callbacks supplied in `LMFlowKernelPluginApi` are call-scoped and thread-affine. Do not retain or invoke those callback pointers asynchronously or after the registration function returns. The registered kernel vtable/factory function pointers are different: their code and any referenced static storage must remain resident for every possible invocation and destruction.

### 5.3 Historical unload hazard and disposition

Historical Issue [#361](https://github.com/laomou/lmflow/issues/361) described a failure path where a library could be unloaded while registry entries still held its vtable/factory pointers. It is **closed as completed**. Current CLI source retains the library handle in the process-wide manager even when a later load/registration step fails, and the plugin guide now states that failed-load handles remain retained until process exit. This is a documented historical resolution, not proof that every host implementation is safe: re-check the ownership rule whenever a new loader or unload API is added.

### 5.4 Trust boundary

ABI validation is not a sandbox. Loading a native plugin executes code in-process (including loader constructors) with host-process privileges. Directory provenance, write permissions, artifact integrity, dependency resolution, and operator approval are deployment/security policy concerns. See #557 for plugin provenance/trust policy; do not imply ABI version checks authenticate a plugin.

## 6. Runtime lifecycle and concurrency contracts

| Area | Contract to preserve | Primary implementation/test evidence |
|---|---|---|
| Kernel lifecycle | Initialize once per instance; BeginRun/EndRun per run generation; Shutdown once for every attempted Initialize, in reverse attempt order. | `core/src/lifecycle.rs`, `graph/lifecycle.rs`; `lifecycle_contract.rs`, `c_abi_v6.rs`. |
| Startup failure | Initialize/BeginRun failure is a graph start failure, not a per-packet `on_error: skip`; best-effort cleanup follows. | `docs/design.md` §§6.3, 7.7; `lifecycle_contract.rs`. |
| Cleanup failure | EndRun/Shutdown failures are accumulated in CleanupReport; they do not replace the primary runtime error and do not stop remaining cleanup. | `lifecycle.rs`; `lifecycle_contract.rs`, `c_abi_v6.rs`. |
| Cancellation | Cancellation is cooperative at graph/runtime boundaries; it cannot safely preempt an executing arbitrary kernel callback. | `docs/design.md` §§6.3, 7.6–7.9; termination/lifecycle tests. |
| Reset | Only after Terminated and idle; closes Run Admission, drains old-generation leases, advances generation, resets run state, and reuses initialized kernel instances/thread pool. | `graph/admission.rs`, `graph/lifecycle.rs`; `reset.rs`, `lifecycle_exclusivity.rs`, `lifecycle_contract.rs`. |
| Executor affinity | Default ThreadPoolExecutor owns worker threads; DelegatingExecutor runs callbacks on the host pump thread. Do not silently change default or imply pump can preempt worker callbacks. | `executor/thread_pool.rs`, `executor/delegating.rs`; executor and lifecycle tests. |
| Callback lock discipline | Do not invoke user/kernel callbacks or payload destructors while holding internal scheduler/queue locks. | `docs/design.md` §§7.0–7.9; `packet_drop_reentrant.rs`, `dispatch_zero_copy.rs`, `owner_drop_callback.rs`. |
| Wait/wakeup | Preserve generation-based lost-wakeup protection and waiter accounting; reset must not clear live waiter ownership. | `graph/poller.rs`, `graph/admission.rs`; poller, reset, and concurrency tests. |
| Error policy | `on_error: skip` applies to per-packet failures only, counts/logs loss, and advances downstream boundary; default is abort. Startup and cleanup are separate. | `docs/design.md` ADR 37 / §7.7; error-policy tests. |
| Backpressure | Internal edges are not given naive producer blocking; global watermarks and input-port backpressure bound memory. | `graph/backpressure.rs`; `internal_backpressure.rs`, `poller_backpressure.rs`, soak tests. |

The source and tests above are evidence locations, not an assertion that this audit executed them. For any lifecycle modification, inspect the full transition logic and the test body, not just the filenames.

## 7. Cross-language and FFI safety

- No Rust panic or C++ exception may unwind across an `extern "C"` callback boundary.
- C++ kernel callbacks/destructors must not throw through the vtable.
- Python callback entry/exit and GIL acquisition/release are centralized in `lmflow/python/src/python_callback.{h,cc}`; arbitrary Python objects are not packet payloads.
- Python interpreter shutdown/finalization and callback teardown are lifecycle-sensitive; do not add background Python callbacks without explicit GIL and interpreter-lifetime analysis.
- The public C header is hand-maintained and authoritative. Rust `repr(C)` definitions and C++ static assertions must remain aligned.
- Thread-local error strings/borrowed string pointers have documented validity windows; callers must copy data they need to retain.

**Evidence:** `lmflow/core/src/ffi/`, `lmflow/include/lmflow/flow.h`, `plugin.h`, `lmflow/cpp/abi_assert.cc`, `lmflow/python/src/python_callback.cc`, `lmflow/core/tests/abi_layout.rs`, `c_abi_v6.rs`, and external C/C++ SDK consumer tests.

## 8. Contract-to-test index

| Contract family | Representative tests / fixtures | What they are intended to guard |
|---|---|---|
| C ABI layout/version | `core/tests/abi_layout.rs`, `core/tests/c_abi_v6.rs`, `cpp/abi_assert.cc`, `cpp/tests/external_c_abi_host.cc` | Struct offsets/sizes, enum values, ABI version, native C consumer. |
| Plugin ABI validation | `cpp/tests/plugin_api_test.cc`, `cpp/tests/plugin_cli_test.cmake`, `cli/tests/*plugin*` | API size/version, Core version marker, entry point and host loading behavior. |
| Packet CoW/ownership | `core/tests/dispatch_zero_copy.rs`, `packet_drop_reentrant.rs`, `owner_drop_callback.rs` | Ownership transfer, drop/re-entry, owner release. |
| Type/Buffer contracts | `core/tests/type_contracts.rs`, `c_abi_v6.rs`, C/C++ ABI fixtures | Type identity, descriptors, Buffer boundary. |
| Lifecycle/reset | `core/tests/lifecycle_contract.rs`, `lifecycle_exclusivity.rs`, `reset.rs` | Callback cadence, cleanup, admission, reset exclusivity. |
| Scheduler/backpressure | `core/tests/internal_backpressure.rs`, `poller_backpressure.rs`, `concurrency.rs`, `max_in_flight.rs` | Deadlock avoidance, bounded memory, concurrency and ordering. |
| Python/GIL | `python/tests/test_python_lifecycle_batch.py`, `test_packet_transfer.py`, `test_load_plugin.py` | Python lifecycle, packet transfer, plugin loading. |
| Cross-language packaging | `cpp/tests/sdk_consumer/`, external C ABI host, Python build/test workflows | Installed SDK consumer compatibility. |
| Sanitizer/concurrency | `CONTRIBUTING.md` and CI TSan workflow | TSan is a required CI gate for the supported job; a green job is scoped to its actual target/configuration. |

## 9. Known boundaries, open questions, and follow-ups

1. **No general plugin unload contract.** CLI/Python intentionally retain DSOs for process lifetime. Any future unload API needs owner tokens/reference tracking across registered factories, live kernels, callback invocations, and destructors before it can safely unload.
2. **Third-party host obligations remain explicit.** Core's lower-level registry stores function pointers; non-CLI hosts must own DSO/factory storage. A registry owner token is not currently established as a universal ABI feature.
3. **Native plugins are trusted code.** ABI checks do not provide sandboxing, signature verification, or provenance. #557 owns policy.
4. **Buffer allocation bounds cannot be proven from a raw pointer alone.** The caller remains responsible for the actual readable allocation range described by the descriptor.
5. **Platform coverage is conditional.** Linux/glibc loader behavior, Windows DLL dependency rules, and macOS dyld behavior differ. Treat platform-specific guide text and exact CI jobs as authoritative; do not extrapolate one platform's result to another.
6. **Performance ADRs are constraints, not blanket permission to optimize.** Any memory-order, scheduler-lock, callback, or wakeup change needs correctness reasoning plus a regression/benchmark appropriate to the affected architecture.
7. **Static audit only.** This document was produced by source/document inspection. It does not claim Rust/C/C++/Python tests, TSan, Miri, packaging, hardware, or dynamic plugin failure reproductions were run.

Related work:
- #544 source-to-module map (PR #560 is the initial map; still requires review/merge).
- #545 module ownership/public interfaces/dependency direction.
- #547 architecture conformance checklist.
- #557 plugin provenance and trust boundary.
- #361 historical plugin DSO unload failure (closed as completed; re-check if loader architecture changes).
- #553/#558/#559 Deploy observability and host integration tasks.

## 10. Exit criteria

- [x] Every numbered ADR in `docs/design.md` §1 (1–45) is indexed.
- [x] Core ABI 6 / Plugin ABI 3 policy and exact currently supported pair are stated.
- [x] Packet/Buffer/type ownership and release-callback constraints are cross-referenced.
- [x] Runtime lifecycle, reset, cancellation, executor, and cleanup contracts are indexed.
- [x] Plugin registration callback lifetime and DSO retention behavior are documented, including #361 disposition.
- [x] Implementation and representative test locations are listed.
- [x] Static evidence is distinguished from executed verification.
- [ ] Maintainers verify the index against every relevant source/test path and approve it as the architecture guardrail.
