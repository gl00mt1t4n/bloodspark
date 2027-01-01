# Architecture Decision Records

This directory records the *why* behind BloodSpark's core architectural decisions so contributors and automated tooling do not accidentally undo them. Each ADR is immutable once accepted; to change a decision, add a new ADR and mark the previous one as `Superseded by NNNN`.

## Index

| ID | Title | Status | Date |
| --- | --- | --- | --- |
| [0001](./0001-generational-storage-pool-arena.md) | Generational `StoragePool` arena and zero-allocation hot paths | Accepted | 2026-12-28 |
| [0002](./0002-pure-blood-zero-ffi-runtime.md) | Pure Blood, zero-FFI runtime with explicit capabilities | Accepted | 2026-12-28 |
| [0003](./0003-strict-typed-errors-over-silent-nan.md) | IEEE-754 `NaN` propagation with strict typed errors on invalid reductions | Accepted | 2026-12-28 |
| [0004](./0004-flat-root-api-and-manifest-enforcement.md) | Flat `bloodspark.*` root API with manifest and golden-file enforcement | Accepted | 2026-12-28 |
| [0005](./0005-epoch-guarded-storage-marks-and-tape-vars.md) | Epoch-guarded `StorageMark` and autograd `Var` handles | Accepted | 2026-12-29 |
| [0006](./0006-sdpa-tape-side-store-and-logsumexp.md) | SDPA tape nodes with a tape-owned side store and saved logsumexp | Accepted | 2027-01-01 |

## Template

```markdown
# NNNN: Short Decision Title

- **Status:** Proposed | Accepted | Superseded by NNNN
- **Date:** YYYY-MM-DD

## Context

What forces, constraints, or problem motivated this decision?

## Decision

What did we decide to do? Reference exact modules, types, and invariants.

## Consequences

What gets easier, what gets harder, and what follow-up constraints apply?
```
