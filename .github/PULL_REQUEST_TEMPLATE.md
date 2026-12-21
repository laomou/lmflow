## Summary

- What changed and why?

## Linked Issue

- Closes # (or Refs #)

## ABI & Guardrail Checklist

- [ ] **Core ABI v6 / Plugin ABI v3 impact:** None or strictly additive (or explicitly approved for a breaking milestone)
- [ ] **Pure-Rust core stays zero-C++** (`lmflow/core` remains publishable without C++ dependencies)
- [ ] **Deterministic regression test added** (required for bug fixes)
- [ ] **`CHANGELOG.md` updated** under `[Unreleased]` (if user-visible)

## Architecture Impact (complete when applicable; see [Architecture Conformance Checklist](../docs/architecture/conformance-checklist.md))

- [ ] Owning module(s), allowed dependencies, and relevant ADRs reviewed.
- [ ] Ownership/lifetime, failure, cancellation, and callback-threading effects addressed where relevant.
- [ ] Relevant regression tests and exact verification evidence listed; unrun checks are disclosed.

## Verification

List exact commands run and any environment/hardware boundaries (e.g. skipped optional tests, software ICD, compile-only cross-builds):

- `...`
