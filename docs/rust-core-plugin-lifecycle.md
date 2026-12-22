# Rust core and plugin lifecycle redesign

Status: implemented with the core ABI v6 lifecycle; historical v5 validation evidence is recorded in #417.
Scope: Rust core in `lmflow/core`, the Rust native-plugin loader in `lmflow/cli/src/plugin.rs`, and the C++/Python lifecycle surfaces required by the lifecycle follow-up.

This document is the design contract for the lifecycle findings tracked by [#396](https://github.com/lmflow-ai/lmflow/issues/396), [#391](https://github.com/lmflow-ai/lmflow/issues/391), [#411](https://github.com/lmflow-ai/lmflow/issues/411), [#415](https://github.com/lmflow-ai/lmflow/issues/415), and [#361](https://github.com/lmflow-ai/lmflow/issues/361). **[Issue #417](https://github.com/lmflow-ai/lmflow/issues/417) is the implementation tracking issue and the single handoff entry point for execution.** This document defines the intended invariants; #417 defines the phased implementation checklist and evidence required to close the work. The original workstream was Rust-owned; the lifecycle follow-up also migrated the C++ and Python lifecycle surfaces required to remove every compatibility adapter. The subsequent create-contract clarification intentionally advances the core ABI to v6.

## 1. Scope and exclusions

### In scope

- The Rust implementation of the public C ABI in `lmflow/core/src/ffi/**`, wherever it exposes or enforces Graph, Input, Poller, Kernel, plugin, callback, or handle lifecycle semantics. The C ABI is part of the core contract, not an afterthought.
- Graph and scheduler lifecycle: `lmflow/core/src/graph.rs`, `graph/lifecycle.rs`, `graph/scheduler.rs`, `graph/backpressure.rs`, `graph/subscription.rs`.
- Kernel instance and registry contracts: `kernel.rs`, `kernel_api.rs`, `kernel_runner.rs`.
- Runtime callback and executor coordination: `runtime.rs`, `executor.rs`.
- Rust implementation of the native plugin loader and registry publication: `lmflow/cli/src/plugin.rs` and the Rust kernel/type registries.
- Rust tests for the above invariants. Rust implementations of the C ABI are in scope only where they enforce these core ownership/lifecycle rules.

### Out of scope

- C++ kernel implementations and C++/Python wrapper details beyond the lifecycle surface migration required by the lifecycle follow-up.
- Backend behavior and unrelated language-binding implementation details.
- FFmpeg/OpenCL/Vulkan adapter and backend behavior.
- Hardware-specific qualification and benchmark redesign.
- Same-raw-pointer concurrent free by a C caller; that is a caller ownership violation, not a Run-lifecycle mechanism.

Issues #392–#395 describe C++ built-in kernel symptoms of the same reset behavior; this change migrates their lifecycle callbacks but does not claim to fix those unrelated state-retention bugs.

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

### 3.2 Kernel callback contract (core ABI v6)

The canonical `LMFlowKernelVTable` and Rust `KernelVTable` have eight explicit lifecycle callbacks:

- `create`: allocate the kernel object. When present, it must return a non-NULL instance pointer;
  returning NULL reports construction failure and is rejected before any lifecycle callback or
  `destroy`. Stateless kernels must set `create` to NULL.
- `get_contract`: declare ports and required side packets.
- `initialize`: initialize graph-instance resources once.
- `begin_run`: reset/prepare per-run state before accepting data.
- `process`: process one activation while the run is active.
- `end_run`: flush/finalize this run.
- `shutdown`: release graph-instance resources.
- `destroy`: destroy the language-level object after shutdown has been attempted.

The Rust `Kernel` trait, `KernelRunner`, C++ `Kernel`, and Python `Kernel` expose matching semantics. There are no legacy Open/Process/Close adapters or alternate ABI paths.

`create == NULL` is the only stateless representation in core ABI v6. A present `create` callback must return a non-NULL instance pointer; NULL reports construction failure and is rejected before any lifecycle callback or `destroy` with the error ``kernel `<name>` create callback returned null``. Core ABI 6 makes this allocation contract explicit. Plugins built for ABI v5 must be rebuilt against the v6 headers and host; the loader rejects missing or non-v6 core-version queries before registration or any kernel callback. Plugins that used a present `create` returning NULL as a stateless shortcut must set `create` to NULL. Plugin registration ABI 3 remains unchanged because the registration API layout and callback contract did not change.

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

The partial-initialization obligation is explicit and identical in the Rust trait adapter, generic v6 path, manual Block adapter, and KernelRunner: Shutdown is valid after every attempted Initialize, including a failing one. A failed Initialize or BeginRun is sticky for that Graph/KernelRunner instance; retry returns the original primary error after best-effort cleanup.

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

All EndRun callbacks for a run observe the same termination snapshot. The first EndRun freezes that snapshot: it uses an already-claimed primary termination, or the current cancellation state, or Normal if neither exists. Every later EndRun reuses the frozen value for both the Rust callback argument and the C context termination kind. When every graph input is closed and the graph is draining naturally, close reserves the Normal outcome before EndRun so cancellation from EndRun is late; a node closing while other graph inputs remain open does not make cancellation late. The natural-close reservation and cancellation claim are serialized by the same termination-state lock: whichever transition acquires that lock first determines the outcome, so a cancellation cannot observe an unreserved normal close, pause, and then claim Cancelled after the reservation has won. The immutable Normal claim is published only at lifecycle completion after output-close host callbacks have run, so an observer error reported during that close can still become the primary Error even though every EndRun already observed Normal. Cleanup errors are reported separately. A late cancellation must not change an already-claimed normal/error termination reason, and a cleanup error must not replace the primary error.

Lifecycle state and cancellation use the same lock order (`state -> termination -> error`). Terminal publication claims Normal while holding the lifecycle state lock, and cancellation takes that lock before claiming Cancelled. Consequently, cancellation cannot slip between the Normal claim and the `Terminated` publication and mark an already-normal graph as cancelled. Explicit `cancel()`, `shutdown()`, and owner teardown all enter cancellation through the same lifecycle-state-locked helper, so zero-node terminal publication uses the same synchronization protocol as every other graph.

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
- The complete discovered plugin set is validated and published through one atomic v6 batch transaction only after registration succeeds.
- There is no unload API; plugin code is intentionally retained for process lifetime.

Preserve these properties. Do not add hot unload or drop a plugin library while the global registry can still call its vtable.

The Rust kernel registry stores raw vtable and factory pointers with process lifetime and currently has no unregister operation. Factory storage must therefore remain valid for as long as the registration remains available (currently process lifetime), not merely until one Graph is destroyed. This contract mismatch is already tracked by #411; fix the public contract or introduce explicit registration ownership before supporting shorter-lived factories.

Issue #361 alleges plugin DSOs can be unloaded while their vtables remain registered. The current `lmflow/cli/src/plugin.rs` has since changed to retain libraries immediately and stage registrations before publication. Reconcile #361 against current HEAD and its regression tests before changing the loader; do not reimplement a fix that is already present.

Plugin ABI version and core ABI version are independent markers. Core ABI is 6 and exposes `lmflow_abi_version() == 6` and `lmflow_kernel_abi_version() == 6`. Plugin ABI is 3 and supplies one canonical `register_kernel` callback plus the host-owned `core_abi_version` marker. Every plugin must also export `lmflow_kernel_plugin_core_abi_version()`. The CLI and Python loaders check plugin ABI 3 and the required core query before resolving or invoking registration; older plugin/core versions are rejected rather than interpreted through another layout.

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

- `KernelVTable`, `LMFlowKernelVTable`, and the Rust `Kernel` trait expose the split; `KernelRunner`, manual Block, and the C++/Python lifecycle surfaces use the same state machine.
- Keep graph-lifetime resources across runs; reset per-run state in BeginRun and flush in EndRun.
- Preserve deterministic initialization order and existing upstream-to-downstream stream termination.
- Ensure partial-init cleanup and best-effort all-node teardown.
- Update KernelRunner to follow the same lifecycle state machine.
- Core ABI is v6-only with marker 6. Plugin ABI 3 registers only v6 kernel vtables and must export the matching core-version query.

### Phase D — Plugin lifetime contract

- Reconcile and update #361 using current source and tests.
- Correct factory lifetime wording tracked by #411.
- DSO lifetime remains process-scoped. Tests compile and load a real v6 C plugin and prove a failed load remains retained and callable.

## 8. Acceptance criteria

- No callback sequence may EndRun a run and then Process in a later run without a new BeginRun.
- Expensive instance resources can survive multiple runs without violating per-run cleanup semantics.
- No old Input send, Input close, or Poller read can mutate or consume state belonging to a later run.
- Reset succeeds only after all admitted operations and run-scoped waiters have exited.
- Waiter counters cannot underflow or be fabricated as zero by reset.
- Primary termination reason is stable; cleanup failures remain observable without stopping cleanup.
- Partial initialization and every teardown failure path have deterministic regression tests.
- KernelRunner and Graph obey the same callback lifecycle.
- Plugin DSOs remain loaded while any registry callback/factory pointer can be used; plugin batch publication remains atomic.
- Core ABI v6 and plugin ABI 3 are the only supported layouts; older plugins/binaries are rejected by version checks before registration and lifecycle callbacks.

## 9. Explicit non-goals

- Rewriting GraphPlan, the scheduler, executor, queue ownership, or subscription architecture.
- Adding plugin hot-unload.
- Making concurrent free/use of one caller-owned raw C handle safe.
- Fixing C++ built-in state bugs in #392–#395. The lifecycle follow-up migrates lifecycle callback names and wrapper plumbing, but does not redesign those stateful kernels.
- Introducing a general resource-dependency graph without a demonstrated use case.


## 10. C ABI is part of the lifecycle design

The C ABI must be designed together with the Rust lifecycle changes. It is the stable boundary used by external kernel implementations and language bindings; changing only the Rust trait while leaving the C vtable or handle semantics ambiguous would create two incompatible lifecycle models.

### 10.1 Compatibility and versioning

- Core ABI v6 and its canonical vtable are the sole supported binary interface; no legacy vtable or lifecycle adapter exists.
- Version negotiation must reject incompatible plugin/core combinations before invoking plugin callbacks.
- Changing the vtable layout or callback semantics requires a new explicit ABI version and a coordinated header/Rust/plugin change.
- Update the C header, Rust vtable definitions, plugin ABI metadata, generated/documented ABI manifests, and conformance tests in the same change series.
- Registration and lifecycle exports use canonical names: `lmflow_register_kernel`, `lmflow_register_plugin_batch`, `lmflow_kernel_runner_initialize`, `lmflow_kernel_runner_end_run`, and the unsuffixed Graph reporting functions. `lmflow_kernel_abi_version()` is the core marker.

### 10.2 Vtable lifecycle mapping

The v6 C vtable expresses the same phases as the Rust Kernel trait:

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

The ABI must preserve the primary Run error while making EndRun/Shutdown failures observable. Do not silently discard cleanup errors or overwrite the original error with a later teardown error. Define a stable status/reporting shape that can represent multiple cleanup failures while preserving the primary termination result.

### 10.5 Required ABI conformance tests

- Plugins reporting an older or unsupported ABI version are rejected before any vtable callback.
- Plugin callback order is Initialize, BeginRun, Process*, EndRun, repeated per run, then Shutdown, Destroy.
- Partial Initialize failure still invokes the documented cleanup path.
- EndRun and Shutdown failures do not skip remaining cleanup callbacks.
- Input send/close and Poller read are run-scoped even when called through C ABI entry points.
- Graph free/cancel races follow the documented handle ownership and wait semantics.
- No callback panic/exception crosses the ABI boundary.

The implementation updates the Rust API, C header, ABI metadata, and FFI tests together. C++ and Python wrappers consume the same v6 lifecycle contract; their lifecycle surfaces are migrated without introducing a second compatibility path.


## 11. Implementation tracking and change control

[Issue #417](https://github.com/lmflow-ai/lmflow/issues/417) is the single implementation tracking issue and handoff entry point for this design. This document is the normative design contract; #417 owns the executable phase checklist, task status, and implementation evidence.

- Execute the work in the order defined by #417 (baseline/inventory, regression tests, Run Admission, Kernel lifecycle, C ABI, plugin lifetime, final validation). Do not skip baseline capture or implement later phases on top of unverified assumptions.
- Keep this design and #417 synchronized. If source inspection or a regression test disproves an assumption here, update the relevant design text and checklist before treating the implementation as complete.
- Every completed checklist item must identify the code change and the test or other evidence that demonstrates it. A code change without the required regression test is not complete.
- Do not mark a phase complete based only on compilation, a successful happy-path test, or static reasoning where deterministic concurrency/ABI tests are required.
- Keep unrelated findings and out-of-scope backend/wrapper work in their own issues; do not expand this lifecycle change into a repository-wide rewrite.

## 12. C ABI compatibility acceptance details

The compatibility requirements in Section 10 are normative. The following evidence is required before claiming the v6 boundary is validated:

- Core ABI v6 and plugin ABI 3 are the only supported versions. There is no dual-mode loader, legacy vtable, or suffix-distinguished ABI symbol family.
- `lmflow/core/tests/c-abi-fixture/fixture.c` is compiled as C by the test fixture crate. `lmflow/core/tests/c_abi_v6.rs` links and exercises it through the public Rust FFI; `lmflow/cli/src/plugin.rs` tests compile and load a real C DSO through the production loader.
- The C plugin fixture validates the host marker and completes canonical v6 registration. Older plugin versions and plugins with missing or non-v6 core-version queries are rejected before their registration callback.
- The C fixture exports `sizeof` probes for the v6 vtable, registration, and plugin API; Rust compares them with its own layouts and pins the core ABI version. Plugin negotiation validates `struct_size`, version, the required plugin core-version query, and the host marker before callbacks are used.
- Native C failure fixtures cover first/middle/last partial Initialize and failed BeginRun. Every EndRun/Shutdown cleanup fails; tests verify all callbacks still run, the sticky primary error is retained, and the JSON cleanup report contains every failure.
- C Input/Poller entry points delegate to the same admitted Graph operations as Rust. Deterministic cross-reset regressions live in `graph/admission_tests.rs`; the native C suite exercises the public handle/status/ownership surface.
- Record the compiler, target, header revision, ABI versions, fixture source, and exact commands/results in #417 before closure. Unsupported target-matrix entries remain explicitly unvalidated.
- C++ and Python wrappers are migrated to the same v6-only lifecycle surface and validated through their existing compatibility tests.

A v6 implementation is not ready to claim ABI compatibility until the actual compiled C fixture and Rust FFI integration tests pass on the supported target matrix. If a target cannot run a test, record it as unvalidated rather than silently treating it as passed.

## 13. Historical validation evidence for #417

This section records the validation performed when core ABI 5 was current. It is historical evidence, not a claim that the current v6 boundary has been validated.

At that time, validation ran on Linux x86_64 with rustc 1.100.1 (LLVM 23.1.5), GCC 13.3.0, and CMake 3.28.3. Core ABI and kernel ABI markers are both 5; the canonical eight-pointer vtable is 64 bytes on this target.

- `cargo fmt --manifest-path lmflow/core/Cargo.toml -- --check`, the equivalent CLI check, and `cargo fmt --manifest-path lmflow/core/tests/c-abi-fixture/Cargo.toml -- --check` passed.
- `cargo clippy --offline --manifest-path lmflow/core/Cargo.toml --all-targets -- -D warnings` and the equivalent CLI check passed.
- `cargo test --offline --manifest-path lmflow/core/Cargo.toml` passed all 160 library tests and every integration/doc test in the default parallel configuration. The two default soak tests and two doctests remain ignored by their existing configuration.
- `cargo test --offline --manifest-path lmflow/cli/Cargo.toml` passed 8 unit, 13 CLI-run, and 11 configuration-CLI tests.
- Deterministic admission regressions were repeated 50 times; lifecycle, native C v5, and plugin-loader regression groups were each repeated 10 times without failure.
- The Graph-drop/Poller cancellation regression suite was repeated 50 times after CI exposed a stale-admission error-mapping race; all runs passed.
- `cmake -S . -B /tmp/lmflow-issue-417-build -DCMAKE_BUILD_TYPE=Release -DLMFLOW_BUILD_SHARED_LIBS=OFF -DLMFLOW_BUILD_CLI=ON` and `cmake --build /tmp/lmflow-issue-417-build -j 4` passed.
- `ctest --test-dir /tmp/lmflow-issue-417-build --output-on-failure` passed all 18 C++ compatibility tests, including public headers, C graph execution, plugin rollback, Python-loader compatibility, and CLI plugin negotiation.
- `git diff --check` passed.

Miri, TSan, ASan, non-Linux targets, and non-x86_64 targets were not run locally. FFmpeg, OpenCL, Vulkan, hardware qualification, and benchmark work remain outside this lifecycle change. The original Rust-owned implementation did not modify C++ or Python wrapper implementations; the follow-up v5-only migration in §14 does migrate them.


## 14. Historical v5-only compatibility removal

The #417 follow-up change removed the temporary dual-ABI compatibility path. At that point core ABI 5 was the only core ABI, plugin ABI 3 was the only plugin ABI, and the only kernel vtable was the canonical eight-pointer `LMFlowKernelVTable` with `initialize/begin_run/process/end_run/shutdown`. The Rust `Kernel` trait, Graph, KernelRunner, manual Block, C++ wrapper, Python binding, bundled kernels, backend adapters, plugins, examples, and tests use the same lifecycle vocabulary. There is no v4 registry, v4 registration export, v2 plugin path, mixed-batch path, Rust Open/Close adapter, or legacy `KernelRunner::start/close` API.

Local validation after the compatibility removal:

- Rust formatting, Clippy with `-D warnings`, and `git diff --check` passed for the core, CLI, and native C fixture.
- The full offline Rust core and CLI test suites passed, including the native C v5 fixture, lifecycle/admission regressions, plugin negotiation, and documentation tests.
- On the final v5-only head, admission and Graph-drop/Poller regressions passed 50/50 repeated runs; lifecycle, native C v5, and CLI plugin groups passed 10/10 repeated runs.
- The C++ Release build and all 18 C++ compatibility tests passed.
- The Python extension built and imported successfully. The unittest suite ran 167 tests: all non-skipped tests passed, with two OpenCV-extension tests and two FFmpeg-kernel tests skipped because the local extension was built without those optional kernels.
- OpenCL and Vulkan adapter builds passed. Adapter/compatibility ctest reported 28 passed, four OpenCL device tests skipped, and zero failed tests.
- Repository scans found no remaining source or test references to the removed v4/v5 dual symbols, plugin ABI v2 path, old runner lifecycle exports, or old Rust/C++/Python Open/Close kernel callbacks.

That follow-up changed the C++ and Python wrapper plumbing and bundled kernel callback names as required by the then-current v5-only decision. It does not fix the separate backend state-reset issues #392–#395. Remote platform CI, sanitizer runs, FFmpeg 7 Python kernels, physical OpenCL devices, and benchmark behavior were not validated locally at that time.

## 15. Core ABI v6 create-contract break

Core ABI 6 is an intentional binary break from ABI 5. The vtable layout, callback signatures, exported host symbols, and lifecycle ordering are unchanged, but the present-`create` NULL rule is now an explicit compatibility boundary: a present `create` must return non-NULL, while stateless kernels omit it. Consequently, ABI v5 plugins must be rebuilt against the v6 headers and host; there is no compatibility loader path.

Plugin registration ABI 3 remains current. To make the independent core version negotiable before registration, every plugin must export `lmflow_kernel_plugin_core_abi_version()` returning `LMFLOW_ABI_VERSION`. The CLI and Python loaders check this required export after plugin ABI 3 and before resolving or calling the registration entry point. Missing, older, or newer core versions are rejected without running registration or any kernel callback. The C++ plugin macro emits all three entry points, and bundled/manual plugin fixtures implement the query explicitly.

The v6 conformance suite is `lmflow/core/tests/c_abi_v6.rs`. CLI and C++ loader regressions compile real DSOs that report core ABI 5 (or omit the query) and prove their registration callback is never reached, while matching v6 fixtures load successfully.
