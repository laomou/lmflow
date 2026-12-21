# Architecture Conformance Checklist

Use this checklist for PRs that change Runtime behavior, public interfaces, plugin loading, graph configuration, packaging/deployment contracts, or architecture documentation. It is intentionally conditional: a typo-only or isolated documentation edit should not be forced through runtime/ABI questions that do not apply.

This checklist supplements code review and CI; it does not replace either. Read it with:

- [Source-to-module map](source-module-map.md)
- [Module ownership and dependency direction](module-ownership.md)
- [ADR / ABI / ownership / lifecycle guardrails](contract-guardrails.md)
- [Authoritative design and ADRs](../design.md)
- [Plugin authoring and host contract](../kernel-plugins.md)

## 1. Classify the change first

- [ ] Identify the owning logical module(s): Core, ABI, SDK, CLI, Plugins, Flow, Deploy.
- [ ] State whether the change is docs-only, internal implementation, public API, ABI, runtime behavior, packaging, or deployment behavior.
- [ ] Link the relevant Issue and ADR(s). If no ADR applies, say why.
- [ ] Check existing open/closed Issues and recent PRs for an existing fix or duplicate report.

If the change crosses module boundaries, name the producer, consumer, public contract, and owner of the state/lifetime involved.

## 2. Mandatory review for architecture-impacting changes

- [ ] **Single Runtime:** Core remains the only owner of scheduling, Packet queues, backpressure, executor policy, and Kernel lifecycle.
- [ ] **Dependency direction:** no forbidden reverse dependency, optional-heavy dependency leak, or module cycle is introduced.
- [ ] **Stable boundary:** Rust-internal calls remain Rust APIs; cross-language consumers use the documented C ABI.
- [ ] **Ownership:** every new handle, Packet, Buffer, callback, factory, and resource has an explicit owner, transfer point, and destruction point.
- [ ] **Failure semantics:** errors preserve the primary failure; cleanup failures remain separately observable; no panic/exception crosses FFI.
- [ ] **Evidence:** deterministic tests/fixtures are named for behavior changes; verification claims state exact commands, CI jobs, and skipped environments.

For changes that do not affect architecture, ABI, runtime behavior, ownership, or public interfaces, explain the limited scope and skip irrelevant sections below.

## 3. Module-boundary prompts (apply only to affected modules)

### Core / Runtime

- [ ] Core still builds as a pure-Rust crate without C++ or optional ML/media framework dependencies.
- [ ] No user/kernel callback or foreign payload destructor is invoked while holding an internal scheduler/queue lock.
- [ ] Packet CoW, fan-out/fan-in, timestamp ordering, input policy, poller behavior, and global watermark/backpressure invariants are preserved.
- [ ] Cancellation remains cooperative; reset respects Terminated/idle state, Run Admission, generation leases, and live waiter ownership.
- [ ] Initialize/BeginRun/Process/EndRun/Shutdown ordering and CleanupReport behavior are preserved.
- [ ] New diagnostics do not introduce unbounded work, blocking I/O, unsafe re-entry, or hidden hot-path cost.

Authoritative references: `docs/design.md` ADR 10–11, 16, 19–21, 28–39, 41–45; §§6–9; `contract-guardrails.md`.

### ABI / FFI

- [ ] Core ABI v6 / Plugin ABI v3 impact is explicitly stated for each surface.
- [ ] For 0.5.x, changes are additive-only; any layout/symbol/enum/callback breaking change is a separately approved versioned proposal.
- [ ] C header declarations, Rust `repr(C)` layouts, C++ static assertions, and external C consumer fixtures agree.
- [ ] Struct size/alignment/offsets, reserved fields, enum values, symbol names, callback calling convention, and error behavior are considered.
- [ ] Ownership transfer, borrowed pointer validity, callback threading/reentrancy, and release behavior are documented.
- [ ] No Rust panic or C++ exception can unwind across the C boundary.

Authoritative references: `flow.h`, `plugin.h`, `core/tests/abi_layout.rs`, `core/tests/c_abi_v6.rs`, `cpp/abi_assert.cc`, ADR 1, 12–15, 42–45.

### SDK / language bindings

- [ ] C++ facade changes do not silently become a C++ ABI promise.
- [ ] Python uses language-neutral built-in packet types; no arbitrary `PyObject` crosses into Core packets.
- [ ] GIL acquisition/release and interpreter shutdown/lifetime are safe for all callback and destructor paths.
- [ ] Rust/C++/Python wrappers map to the same underlying ownership and lifecycle semantics.
- [ ] Installed SDK consumer, Python typing/stubs, and package metadata are updated when applicable.

Authoritative references: ADR 1, 4–10, 13, 26; `python_callback.{h,cc}`; Python lifecycle/packet tests.

### Plugins / Plugin Loader

- [ ] Plugin ABI 3 and required Core ABI 6 are validated before registration is invoked.
- [ ] Registration is synchronous and thread-affine; registration callbacks are not retained past the entry-point call.
- [ ] Registry publication is transactional; failed validation does not leave partial registrations.
- [ ] DSO/factory storage outlives every registered callback, kernel instance, and destructor that can execute.
- [ ] Any unload behavior has an explicit owner/reference protocol; process-lifetime retention is not replaced with unsafe best-effort unloading.
- [ ] Plugin discovery path, trust/provenance, dependency resolution, and platform-specific loader behavior are documented.
- [ ] Plugin code remains optional/out-of-tree where required; Core does not depend on concrete plugin implementations.

Authoritative references: `plugin.h`, `cli/src/plugin.rs`, `docs/kernel-plugins.md`, #361, #557.

### Flow

- [ ] Parsing, include/subgraph expansion, validation, type/port resolution, and planning remain build-time/configuration concerns.
- [ ] The output is a validated graph description consumed by Core.
- [ ] No duplicate Scheduler, Packet queue, executor, backpressure, cancellation, or Kernel lifecycle is introduced.
- [ ] YAML schema, diagnostics, and CLI preflight behavior remain consistent.

Authoritative references: ADR 17–19, 24–27, 41–42; `core/src/config.rs`, `expand.rs`, `graph/build.rs`.

### CLI

- [ ] CLI remains a host/orchestration layer; it does not reimplement Core runtime state transitions.
- [ ] Plugin loading and process-level DSO ownership remain host responsibilities.
- [ ] Command output, exit codes, signal-to-cancellation behavior, and diagnostics are tested when changed.

Authoritative references: `cli/src/main.rs`, `cli/src/plugin.rs`, `docs/kernel-plugins.md`.

### Deploy

- [ ] Deployment/service supervision uses host-facing interfaces and does not mutate Core internals.
- [ ] Health/readiness semantics are distinguished from process liveness and graph/runtime state.
- [ ] Metrics/log/trace export does not block Core hot paths.
- [ ] Container/systemd/platform claims match actual packaging and CI evidence.

Authoritative references: `docs/production-readiness.md`, #553, #558, #559.

## 4. Verification and evidence requirements

For every behavior-changing PR, provide:

- [ ] Exact regression test names and the failure mode they prevent.
- [ ] Exact commands run (not just “tests pass”).
- [ ] Relevant CI jobs and their actual conclusion.
- [ ] Skipped optional backends, sanitizers, hardware, and platform coverage.
- [ ] Clear separation of compile-only cross-builds, software ICDs, emulators, and physical-device tests.
- [ ] If tests were not run, say so and explain the reason.

For docs-only changes, validate links, paths, version numbers, and consistency with the source/header; do not claim runtime verification.

## 5. Confirmed architectural defects

If review discovers a concrete defect:

1. Reproduce it or establish a deterministic source-level control-flow proof; distinguish proven behavior from a risk hypothesis.
2. Check the relevant ADR and the complete current implementation to determine whether the historical constraint still applies.
3. Search existing Issues and recent PRs; do not create duplicates or report already-fixed behavior.
4. Open a focused Issue with affected source path/symbol, trigger conditions, impact, evidence, and a deterministic regression-test proposal.
5. Keep the broad architectural refactor separate from the focused correctness fix unless the two cannot be safely separated.

Do not hide a confirmed correctness or safety defect inside a broad cleanup PR.

## 6. Representative PR evaluation

This initial checklist was evaluated against two recent merged architecture-impacting PRs. This is a retrospective documentation review, not a new independent execution of their tests.

### PR #533 — Packet ownership transfer / zero-copy dispatch

- **Boundary:** Core scheduler/dispatch and Packet ownership.
- **ADR alignment:** CoW/ownership, lock discipline, backpressure, and pop/dispatch invariants were addressed in the PR rationale.
- **Regression evidence:** added deterministic tests in `core/tests/dispatch_zero_copy.rs`, including a staged poller-blocking case that exposed the extra-reference CoW race.
- **Verification record:** the PR reports fmt, clippy, full Core tests, targeted release regressions, and CLI tests; the PR commit has all 16 repository check runs completed successfully, including required TSan.
- **Checklist result:** passes the reviewed evidence/boundary criteria. The checklist would require the reviewer to verify the exact lock/destructor path and not infer safety merely from a green CI badge.

### PR #539 — Installed plugin SDK and Python `load_plugin`

- **Boundary:** SDK packaging, Plugin Loader host behavior, and cross-language loading.
- **ABI impact:** PR explicitly states no Core ABI v6 / Plugin ABI v3 changes.
- **Ownership/lifetime:** documents canonical-path idempotence, process-lifetime DSO retention, and atomic registry rollback.
- **Regression evidence:** adds C++ loader tests, Python `test_load_plugin.py`, and an installed SDK plugin consumer smoke test.
- **Verification record:** PR reports CMake SDK matrix and Python suite; the PR commit has all 16 repository check runs completed successfully, including Windows/macOS/Linux-related jobs and required TSan.
- **Checklist result:** passes the reviewed boundary/evidence criteria. A reviewer should still verify platform-specific loader claims against the corresponding job rather than generalize one platform's result to all hosts.

## 7. Maintenance

Update this checklist when an ADR is added/superseded, an ABI major version changes, a new host/plugin loader is introduced, or module ownership changes. Keep it concise; move detailed contract definitions into the guardrail and module-ownership documents rather than duplicating them here.
