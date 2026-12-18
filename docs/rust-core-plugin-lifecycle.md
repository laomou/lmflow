# Rust core and plugin lifecycle redesign

Status: implemented in the Rust core; validation evidence is recorded in #417
Scope: Rust core in `lmflow/core` and the Rust native-plugin loader in `lmflow/cli/src/plugin.rs`.

This document is the design contract for the lifecycle findings tracked by [#396](https://github.com/laomou/lmflow/issues/396), [#391](https://github.com/laomou/lmflow/issues/391), [#411](https://github.com/laomou/lmflow/issues/411), [#415](https://github.com/laomou/lmflow/issues/415), and [#361](https://github.com/laomou/lmflow/issues/361). **[Issue #417](https://github.com/laomou/lmflow/issues/417) is the implementation tracking issue and the single handoff entry point for execution.** This document defines the intended invariants; #417 defines the phased implementation checklist and evidence required to close the work. It deliberately narrows the implementation scope to Rust-owned code.

## 1. Scope and exclusions

### In scope

- The Rust implementation of the public C ABI in `lmflow/core/src/ffi/**`, wherever it exposes or enforces Graph, Input, Poller, Kernel, plugin, callback, or handle lifecycle semantics. The C ABI is part of the core contract, not an afterthought.
- Graph and scheduler lifecycle: `lmflow/core/src/graph.rs`, `graph/lifecycle.rs`, `graph/scheduler.rs`, `graph/backpressure.rs`, `graph/subscription.rs`.
- Kernel instance and registry contracts: `kernel.rs`, `kernel_api.rs`, `kernel_runner.rs`.
- Runtime callback and executor coordination: `runtime.rs`, `executor.rs`.
- Rust implementation of the native plugin loader and registry publication: `lmflow/cli/src/plugin.rs` and the Rust kernel/type registries.
- Rust tests for the above invariants. Rust implementations of the C ABI are in scope only where they enforce these core ownership/lifecycle rules.

### Out of scope

- C++ kernel implementations and C++ SDK wrapper implementation details (but their ABI compatibility requirements must be considered).
- Python binding implementation details (but their ABI compatibility requirements must be considered).
- FFmpeg/OpenCL/Vulkan adapter and backend behavior.
- Hardware-specific qualification and benchmark redesign.
- Same-raw-pointer concurrent free by a C caller; that is a caller ownership violation, not a Run-lifecycle mechanism.

Issues #392–#395 describe C++ built-in kernel symptoms of the same reset behavior, but their implementation is outside this scope. The Rust lifecycle contract must be fixed independently of those C++ kernels.

## 2. First-principles diagnosis

The previous Graph reset design conflated two different lifetimes:

1. **Kernel instance lifetime** — the object and expensive graph-scoped resources may survive several runs.
2. **Run lifetime** — input queues, timestamps, flush state, cancellation, and per-run resources are created and terminated once per run.

Before this change, `reset()` preserved `NodeSched::opened`; the next `start()` skipped `KernelPhase::Open`. However, each run still reached `KernelPhase::Close`. The public lifecycle was therefore asymmetric: Open once, Close once per run, then Process again without Open. This was the root defect in #396, not a collection of unrelated state-reset bugs in individual kernels.

The same separation was missing at the external-operation boundary: `reset()` proved that internal workers were idle, but did not prove that every host operation blocked in send/close/poll had left the previous run.

The solution is **not** a Graph rewrite. Keep the arena, scheduler, executor, queue, and subscription architecture. Introduce explicit lifecycle boundaries and one Run-admission protocol.

## 3. Target lifecycle model

### 3.1 Three independent state domains

```text
Kernel instance:
Created -> Initialized -----------------> Shutdown -> Destroyed
                    |                     ^
                    |                     |
Run N:         BeginRun -> Process* -> EndRun
Run N+1:       BeginRun -> Process* -> EndRun

External operations for Run N:
Accepting -> Closing -> Quiescent -> Reset -> Run N+1 Accepting
```

- Instance state owns graph-lifetime resources.
- Run state owns per-run state and stream termination.
- Admission state owns the set of external operations that may still touch a particular run.

These states must not be represented by one `opened` boolean or inferred from worker idleness alone.

### 3.2 Kernel callback contract (v5; v4 remains frozen)

The current v4 `LMFlowKernelVTable` has `create/get_contract/open/process/close/destroy`. Do not append or reinterpret fields under ABI v4.

ABI v5 introduces a separate symbol family and vtable with explicit phases:

- `create`: allocate the kernel object.
- `get_contract`: declare ports and required side packets.
- `initialize`: initialize graph-instance resources once.
- `begin_run`: reset/prepare per-run state before accepting data.
- `process`: process one activation while the run is active.
- `end_run`: flush/finalize this run.
- `shutdown`: release graph-instance resources.
- `destroy`: destroy the language-level object after shutdown has been attempted.

The Rust `Kernel` trait and `KernelRunner` expose matching semantics. The deprecated Rust `open`/`close` hooks remain source-compatible adapters: `open` is called by the default `initialize`, `close` by the default `end_run`, and a successful legacy `open` still owes one final `close` at Shutdown if no run was ended. Frozen C ABI v4 keeps its original per-run `open/process/close` cadence; it is never reinterpreted as v5.

### 3.3 Ordering and failure rules

- Initialize nodes in deterministic configuration order. Data-flow topology is not a resource-dependency declaration.
- Shutdown in reverse attempted-Initialize order, including the node whose Initialize failed.
- BeginRun in deterministic configuration order.
- EndRun preserves the current upstream-before-downstream flush/close propagation; do not replace it with arbitrary reverse-topological cleanup.
- A failed Initialize may have acquired partial resources. Shutdown must be safe after partial initialization, including for the node whose Initialize returned an error.
- A failed BeginRun claims one Error termination. Every node whose BeginRun was attempted receives EndRun in upstream-before-downstream order, including the failing node; all attempted Initialize nodes then receive Shutdown in reverse order.
- EndRun failure must not prevent other nodes from receiving EndRun or any node from receiving Shutdown.
- Shutdown failure must not prevent remaining nodes from being shut down and destroyed.
- Cleanup failures are collected separately; they must not overwrite the primary processing/cancellation error.
- Rust panic and foreign exceptions must never cross the C ABI.
- Destructors remain non-panicking. Fallible cleanup belongs in Shutdown; object destruction is still attempted after cleanup failure.

The partial-initialization obligation is explicit and identical in the Rust trait adapter, generic v5 path, manual Block adapter, and KernelRunner: Shutdown is valid after every attempted Initialize, including a failing one. A failed Initialize or BeginRun is sticky for that Graph/KernelRunner instance; retry returns the original primary error after best-effort cleanup.

### 3.4 Termination reason

Choose one immutable Run termination result when the run first terminates:

```rust
enum RunTermination {
    Normal,
    Error(Error),
    Cancelled,
}

struct CleanupReport {
    failures: Vec<CleanupFailure>,
}
```

All EndRun callbacks for a run observe the same termination snapshot. Cleanup errors are reported separately. A late cancellation must not change an already-claimed normal/error termination reason, and a cleanup error must not replace the primary error.

## 4. Run admission and quiescence

GraphInner owns a small Run-admission object. It is not a global lifecycle lock. An operation holds an RAII generation lease across its own queue/commit/wait work, including callbacks it may pump; no lifecycle mutex is held across those waits. Reset/shutdown close the gate and drain leases before touching run-owned state.

Each admitted operation obtains a Run-scoped lease containing the run generation. The lease is released on every return/unwind path.

Required operations:

- Input send / try_send.
- External input close / close-all-inputs.
- Blocking and nonblocking Poller reads (`next`, `next_result`, `try_next`, event variants, and timeout variants).
- `wait_done`, `wait_done_timeout`, `wait_until_idle`, and `wait_until_idle_timeout`, because they pump and mutate scheduler/run state.
- Any other host operation that can block while retaining access to mutable per-run ingress/subscription state.

Protocol:

1. Running/Accepting: new operations may acquire a lease for generation N.
2. Closing: reject new mutating operations; publish close/cancel intent and wake blocked operations.
3. Existing leases for N must either complete within N or return Closed/Cancelled. They must never resume against generation N+1.
4. Wait until all leases for N are released.
5. Only then may reset clear per-run state and publish generation N+1.
6. Start opens admission for N+1 only after all reset work is complete.

A generation check by itself is insufficient: checking the generation and then dispatching has a check/act race. Admission and the commit point for a send must be coordinated so that Closing cannot race between validation and enqueue.

Do not hold a lifecycle mutex or read lock for the full duration of a blocking send or poll. Use a short critical section to acquire a lease, then release it before waiting/callback execution.

### 4.1 Poller contract

Poller handles and subscriptions may remain reusable across Graph runs. A single blocking read, however, belongs to one run generation. Once that run terminates, the old read must return EOF/Closed/Cancelled and must not consume packets published by a later run.

This preserves handle reuse without allowing an old call to cross a run boundary. A read started before `start()` is admitted for the current generation and may wait for and consume the first run; it is not a permanent cross-generation subscription. Closing admission wakes it with Closed/Cancelled, and the same handle can be reused after reset.

### 4.2 Waiter counters

`Activity.waiters` and `BackpressureStats.active_waiters` are ownership counters: only the code path that increments a waiter may decrement it.

- Reset must never force these counters to zero while waiters can still be alive.
- Quiescence must guarantee all run-scoped waiters have exited before reset.
- After quiescence, reset may assert that the counts are zero and clear only historical statistics.
- If a future design intentionally permits waiters to outlive a run, counters must be generation-scoped rather than globally reset.

## 5. Side-packet consistency

Side packets are documented as retained graph constants and may be cached by a kernel during initialization. Once any kernel has successfully initialized, inserting or replacing a side packet must be rejected, including after reset. This aligns Graph with KernelRunner and prevents a later Context from exposing a new value while a retained kernel instance still uses the old cached value.

If mutable per-run side-packet inputs are needed later, add a distinct per-run API and lifecycle hook. Do not overload the graph-constant setter.

Track this behavior with #391 and add a regression test for a kernel that caches a side packet during initialization.

## 6. Plugin registry and DSO lifetime

The current Rust loader already follows an important safety rule:

- `load_one()` retains each successfully opened DSO in the process-wide `PluginManager` before symbol lookup or plugin callbacks.
- Plugin callbacks stage kernel/type registrations in a private batch.
- The complete discovered plugin set is validated and published through one mixed v4/v5 batch transaction only after registration succeeds.
- There is no unload API; plugin code is intentionally retained for process lifetime.

Preserve these properties. Do not add hot unload or drop a plugin library while the global registry can still call its vtable.

The Rust kernel registry stores raw vtable and factory pointers with process lifetime and currently has no unregister operation. Factory storage must therefore remain valid for as long as the registration remains available (currently process lifetime), not merely until one Graph is destroyed. This contract mismatch is already tracked by #411; fix the public contract or introduce explicit registration ownership before supporting shorter-lived factories.

Issue #361 alleges plugin DSOs can be unloaded while their vtables remain registered. The current `lmflow/cli/src/plugin.rs` has since changed to retain libraries immediately and stage registrations before publication. Reconcile #361 against current HEAD and its regression tests before changing the loader; do not reimplement a fix that is already present.

Plugin ABI version and core ABI version are separate compatibility markers. Core ABI v4 and its `lmflow_abi_version() == 4` marker remain frozen. The v5 kernel symbol family reports `lmflow_kernel_abi_version_v5() == 5`. Plugin ABI v2 remains unchanged; plugin ABI v3 preserves the exact v2 prefix and appends `register_kernel_v5` plus the host-owned `core_abi_v5` marker. The CLI accepts v2 plugins in normal mode and v2/v3 plugins in `--kernel-abi-v5` mode; v5 mode requires plugin ABI 3. A v3 plugin may stage v4 and v5 kernels together, and both families publish atomically.

## 7. Implementation sequence and evidence

The phases below are complete in this change series. #417 remains the tracking record for exact commands, platform coverage, and residual limitations.

### Phase A — Lock down current behavior with tests

- `lmflow/core/tests/lifecycle_contract.rs` records exact Graph and KernelRunner callback order across two runs, including per-run state preparation.
- Test two successful runs and assert exact callback order.
- Inject Initialize failure after partial resource acquisition; assert cleanup is attempted.
- Inject EndRun failure; assert all remaining EndRun and all Shutdown callbacks still run.
- Inject Shutdown failure in one node; assert other nodes still shut down and all objects are destroyed.
- Add side-packet replacement-after-reset rejection test.
- `lmflow/core/src/graph/admission_tests.rs` uses channels, atomics, and a gated callback to block a real send at the watermark and exercise close, timed-out wait, cancellation, and reset.
- The blocked Poller regression waits until `Activity.waiters == 1`, resets, joins the old reader, and proves the reused handle returns only the next run's packet.
- Assert Activity and backpressure waiter counts are zero at reset; do not use timing-only race tests.

### Phase B — Implement Run admission

- `lmflow/core/src/graph/admission.rs` implements generation-scoped RAII leases and close/drain/reopen.
- Route mutating external ingress/close APIs through admission.
- Make blocked operations wake on Closing and revalidate their generation at the enqueue/consume commit point.
- Wait for leases to drain before reset.
- Remove unconditional resetting of live waiter counts.
- Keep read-only diagnostics outside the admission protocol unless they access mutable run-owned state.

### Phase C — Implement the instance/run callback split

- `KernelV5Table`, `LMFlowKernelV5Table`, and the Rust `Kernel` trait expose the split; `KernelRunner` and manual Block use the same state machine.
- Keep graph-lifetime resources across runs; reset per-run state in BeginRun and flush in EndRun.
- Preserve deterministic initialization order and existing upstream-to-downstream stream termination.
- Ensure partial-init cleanup and best-effort all-node teardown.
- Update KernelRunner to follow the same lifecycle state machine.
- Core ABI v4 stays frozen; the independent v5 marker is 5. Plugin ABI v3 extends the frozen v2 prefix for v5 registration.

### Phase D — Plugin lifetime contract

- Reconcile and update #361 using current source and tests.
- Correct factory lifetime wording tracked by #411.
- DSO lifetime remains process-scoped. Tests compile and load a real mixed v4/v5 C plugin and prove a failed load remains retained and callable.

## 8. Acceptance criteria

- No callback sequence may Close/EndRun a run and then Process in a later run without a new BeginRun.
- Expensive instance resources can survive multiple runs without violating per-run cleanup semantics.
- No old Input send, Input close, or Poller read can mutate or consume state belonging to a later run.
- Reset succeeds only after all admitted operations and run-scoped waiters have exited.
- Waiter counters cannot underflow or be fabricated as zero by reset.
- Primary termination reason is stable; cleanup failures remain observable without stopping cleanup.
- Partial initialization and every teardown failure path have deterministic regression tests.
- KernelRunner and Graph obey the same callback lifecycle.
- Plugin DSOs remain loaded while any registry callback/factory pointer can be used; plugin batch publication remains atomic.
- Existing v4 binaries/plugins remain usable through the frozen v4 path; a v5-only load rejects them by version checks rather than interpreting them using the v5 layout.

## 9. Explicit non-goals

- Rewriting GraphPlan, the scheduler, executor, queue ownership, or subscription architecture.
- Adding plugin hot-unload.
- Making concurrent free/use of one caller-owned raw C handle safe.
- Fixing C++ built-in state bugs in #392–#395 in this Rust-only workstream.
- Introducing a general resource-dependency graph without a demonstrated use case.


## 10. C ABI is part of the lifecycle design

The C ABI must be designed together with the Rust lifecycle changes. It is the stable boundary used by external kernel implementations and language bindings; changing only the Rust trait while leaving the C vtable or handle semantics ambiguous would create two incompatible lifecycle models.

### 10.1 Compatibility and versioning

- Keep ABI v4 layout and behavior unchanged for existing binaries.
- Introduce the lifecycle split only under a new incompatible ABI version (v5); do not append fields to a v4 vtable or reinterpret existing `open/close` callbacks.
- Version negotiation must reject incompatible plugin/core combinations before invoking plugin callbacks.
- Update the C header, Rust vtable definitions, plugin ABI metadata, generated/documented ABI manifests, and conformance tests in the same change series.
- V5 is a new symbol family (`lmflow_register_kernel_v5`, `lmflow_register_plugin_batch_v5`, and the `_v5` runner/reporting functions) with `LMFlowKernelV5Table`; v4 symbols and `LMFlowKernelVTable` are unchanged. `lmflow_kernel_abi_version_v5()` is the independent core marker.

### 10.2 Vtable lifecycle mapping

The v5 C vtable must express the same phases as the Rust Kernel trait:

- `initialize` / `begin_run` / `process` / `end_run` / `shutdown` / `destroy`.
- Callback ownership and whether a callback is legal after partial initialization must be explicit.
- All callbacks return status through the ABI; Rust panics and C++ exceptions must not cross the boundary.
- `destroy` must be non-throwing/non-panicking and must not be the only place where fallible resource cleanup occurs.
- EndRun receives one immutable Run termination reason; cleanup failures are reported separately from the primary Run result.

### 10.3 Opaque handle and operation semantics

- Document ownership for Graph, Input, Poller, KernelRunner, and registration handles: who creates, retains, closes, and frees each handle.
- A raw caller-owned handle must not be concurrently freed while another thread uses that same pointer unless the ABI explicitly adds a synchronized shared-handle mechanism. Do not imply that an internal `Arc` makes a freed raw pointer safe to dereference.
- Distinguish handle lifetime from Run lifetime. Keeping an Input/Poller handle alive must not let an operation admitted in Run N submit/consume data in Run N+1.
- External mutating/blocking calls must enter the same Run Admission protocol as Rust APIs. At minimum, cover input send, input close/close-all, and poller reads; specify cancellation, EOF, timeout, and reset behavior.
- Graph destruction must prevent new operations, cancel active work, wait for operations that have been admitted under the documented ownership model, and only then release callbacks/instances. If the ABI cannot safely coordinate a given caller-owned handle, state the caller synchronization requirement explicitly.
- Callback reentrancy rules must be explicit. In particular, document which callbacks may call Graph APIs and which must only signal/wake the host.

### 10.4 Error and cleanup reporting

The ABI must preserve the primary Run error while making EndRun/Shutdown failures observable. Do not silently discard cleanup errors or overwrite the original error with a later teardown error. Define a stable status/reporting shape that can represent multiple cleanup failures without requiring a breaking change to existing v4 status functions.

### 10.5 Required ABI conformance tests

- v4 plugin is rejected by v5-only loader before any vtable callback.
- v5 plugin callback order is Initialize, BeginRun, Process*, EndRun, repeated per run, then Shutdown, Destroy.
- Partial Initialize failure still invokes the documented cleanup path.
- EndRun and Shutdown failures do not skip remaining cleanup callbacks.
- Input send/close and Poller read are run-scoped even when called through C ABI entry points.
- Graph free/cancel races follow the documented handle ownership and wait semantics.
- No callback panic/exception crosses the ABI boundary.

The implementation must update Rust API, C header, ABI metadata, and Rust-side FFI tests as one coordinated compatibility change. This does not pull C++ or Python wrapper internals into the review scope; it means the public ABI contract they consume is designed and validated alongside Rust core.


## 11. Implementation tracking and change control

[Issue #417](https://github.com/laomou/lmflow/issues/417) is the single implementation tracking issue and handoff entry point for this design. This document is the normative design contract; #417 owns the executable phase checklist, task status, and implementation evidence.

- Execute the work in the order defined by #417 (baseline/inventory, regression tests, Run Admission, Kernel lifecycle, C ABI, plugin lifetime, final validation). Do not skip baseline capture or implement later phases on top of unverified assumptions.
- Keep this design and #417 synchronized. If source inspection or a regression test disproves an assumption here, update the relevant design text and checklist before treating the implementation as complete.
- Every completed checklist item must identify the code change and the test or other evidence that demonstrates it. A code change without the required regression test is not complete.
- Do not mark a phase complete based only on compilation, a successful happy-path test, or static reasoning where deterministic concurrency/ABI tests are required.
- Keep unrelated findings and out-of-scope backend/wrapper work in their own issues; do not expand this lifecycle change into a repository-wide rewrite.

## 12. C ABI compatibility acceptance details

The compatibility requirements in Section 10 are normative. The following evidence is required before claiming the v5 boundary is validated:

- Preserve a frozen v4 reference: retain the v4 public declarations/layout and compatibility behavior as a baseline. Any intentional v4 bug fix must be separately identified and must not silently change v4 struct layout or callback interpretation.
- `lmflow/core/tests/c-abi-fixture/fixture.c` is compiled as C by the test fixture crate. `lmflow/core/tests/c_abi_v5.rs` links and exercises it through the public Rust FFI; `lmflow/cli/src/plugin.rs` tests compile and load a real C DSO through the production loader.
- Normal mode accepts plugin ABI v2 and v3; `--kernel-abi-v5` rejects anything below v3 before the registration callback. The supported C v3 fixture validates the host marker and completes mixed registration. Frozen C v4 kernels retain per-run Open/Process/Close cadence.
- The C fixture exports `sizeof` probes for the v5 vtable, registration, and v3 plugin API; Rust compares them with its own layouts and pins v4 ABI/table sizes. Plugin negotiation validates `struct_size`, version, and the host marker before appended fields are used.
- Native C failure fixtures cover first/middle/last partial Initialize and failed BeginRun. Every EndRun/Shutdown cleanup fails; tests verify all callbacks still run, the sticky primary error is retained, and the JSON cleanup report contains every failure.
- C Input/Poller entry points delegate to the same admitted Graph operations as Rust. Deterministic cross-reset regressions live in `graph/admission_tests.rs`; the native C suite exercises the public handle/status/ownership surface.
- Record the compiler, target, header revision, ABI versions, fixture source, and exact commands/results in #417 before closure. Unsupported target-matrix entries remain explicitly unvalidated.
- Treat C++ and Python wrappers as downstream compatibility consumers: wrapper implementation changes remain out of scope, but their consumed declarations and supported ABI versions must be checked before release.

A v5 implementation is not ready to claim ABI compatibility until the actual compiled C fixture and Rust FFI integration tests pass on the supported target matrix. If a target cannot run a test, record it as unvalidated rather than silently treating it as passed.

## 13. Recorded validation evidence

Validated on Linux x86_64 with rustc 1.100.1 (LLVM 23.1.5), GCC 13.3.0, and CMake 3.28.3. The v4 ABI marker remains 4 and the v4 vtable remains 48 bytes on this target; the independent v5 kernel marker is 5.

- `cargo fmt --manifest-path lmflow/core/Cargo.toml -- --check`, the equivalent CLI check, and `cargo fmt --manifest-path lmflow/core/tests/c-abi-fixture/Cargo.toml -- --check` passed.
- `cargo clippy --offline --manifest-path lmflow/core/Cargo.toml --all-targets -- -D warnings` and the equivalent CLI check passed.
- `cargo test --offline --manifest-path lmflow/core/Cargo.toml` passed all 160 library tests and every integration/doc test in the default parallel configuration. The two default soak tests and two doctests remain ignored by their existing configuration.
- `cargo test --offline --manifest-path lmflow/cli/Cargo.toml` passed 8 unit, 13 CLI-run, and 11 configuration-CLI tests.
- Deterministic admission regressions were repeated 50 times; lifecycle, native C v5, and plugin-loader regression groups were each repeated 10 times without failure.
- The Graph-drop/Poller cancellation regression suite was repeated 50 times after CI exposed a stale-admission error-mapping race; all runs passed.
- `cmake -S . -B /tmp/lmflow-issue-417-build -DCMAKE_BUILD_TYPE=Release -DLMFLOW_BUILD_SHARED_LIBS=OFF -DLMFLOW_BUILD_CLI=ON` and `cmake --build /tmp/lmflow-issue-417-build -j 4` passed.
- `ctest --test-dir /tmp/lmflow-issue-417-build --output-on-failure` passed all 18 C++ compatibility tests, including public headers, C graph execution, plugin rollback, Python-loader compatibility, and CLI plugin negotiation.
- `git diff --check` passed.

Miri, TSan, ASan, non-Linux targets, and non-x86_64 targets were not run. FFmpeg, OpenCL, Vulkan, hardware qualification, and benchmark work remain outside this lifecycle change. C++ and Python wrapper implementations were not modified.
