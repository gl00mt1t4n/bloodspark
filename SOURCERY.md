# BloodSpark — Sourcery PR Review Rules

Authoritative review checklist for `sourcery-ai[bot]` on BloodSpark pull requests. Focus exclusively on **correctness, memory/invariant safety, numerical fidelity, and governance compliance** — skip cosmetic style nitpicks.

## 1. Core & Memory Invariants (`src/core/`, `src/autograd/`)
- **Zero-allocation hot paths:** Flag any heap allocation (`Vec.new`, unbounded `.push`, dynamic allocation) inside `@budget(max_heap_allocs: 0)` functions, forward ops, backward passes, or optimizer steps.
- **Zero-copy views:** `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, and `squeeze` must never copy backing storage.
- **Generational & bounds safety:** Every `StorageId`, `StorageMark`, `Tape`/`Var`, and `GradStore` lookup in `src/core/storage.blood` and `src/autograd/tape.blood` must enforce `epoch`/`gen` checks. Flag unchecked `u64` index/stride arithmetic in `src/core/layout.blood`.

## 2. External `.Git` Consumer Hygiene & Capabilities
- **No `verify` or `std.dbg` in library files:** Flag any `test` block using `verify` or `std.dbg` inside `lib.blood` or any non-`*_tests.blood` file under `src/`. All tests belong in sibling `*_tests.blood` files or `tests/`.
- **Pure tensor math & typed errors:** Tensor math and autograd must take **no** host capabilities (`std.sys.Fs`, `std.sys.Stdio`, `std.sys.Random`). Propagate typed `fails { ... }` errors with zero silent catch-all arms (`lint[silent_catch]`).

## 3. Numerical Fidelity & Testing (`src/ops/`, `tests/`)
- **IEEE-754 `NaN` propagation:** Flag SIMD `min`/`max`/clamp lanes or strided loops that silently drop `NaN`.
- **Parity & gradcheck:** New or modified ops in `src/ops/` must cover both contiguous SIMD and strided paths (`f32` `<= 1e-5`, `f64` `<= 1e-12`), `f64` finite-difference gradcheck, and `pkg/verify` op-laws.
- **Public API manifest & golden snapshot:** Any `pub fn` added/modified/removed in `lib.blood` must update `tests/invariants/manifest.blood` and `tests/invariants/api.golden`; any `pub fn` in `src/**/*.blood` must update `tests/invariants/api.golden` (or be `priv fn` if internal).

## 4. Formal Verification Spec-Code Sync (`scripts/formal/`, `formal/`)
- **Layout SMT sync:** Changes to `src/core/layout.blood` indexing, slicing, or broadcasting must stay in sync with `scripts/formal/verify_layout_z3.py`.
- **State-machine sync:** Changes to `src/core/storage.blood` or `src/autograd/tape.blood` lifecycle transitions must stay in sync with `formal/storage_pool.qnt` and `formal/tape.qnt`.

## 5. Governance, Docs, Packaging, Versioning & Licensing
- **Engineering log:** Any PR modifying `src/`, `lib.blood`, or `formal/` must append a concise entry at the top of `docs/handbook/ENGINEERING_LOG.md`.
- **ADRs:** Any PR changing load-bearing core invariants (`storage.blood`, `layout.blood`, `tape.blood`, `src/io/`, threading/backend seams) must add/update an ADR under `docs/adr/` (and `docs/adr/README.md`) or state an explicit `ADR-Exempt: <reason>`.
- **Changelog:** `CHANGELOG.md` is **auto-managed by Release Please** from Conventional Commits — **do NOT flag missing manual `CHANGELOG.md` edits**.
- **Version sync & toolchain pinning:** `package.blood` version must match `lib.blood` (`scripts/check_version_sync.py`). Blood toolchain version bumps must stay synchronized across `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `scripts/verify_release.sh`, `README.md`, `CONTRIBUTING.md`, `AGENTS.md`, and `docs/handbook/GOVERNANCE.md`.
- **Licensing & public hygiene:** Preserve `LICENSE` and never commit local-only files, secrets, or machine-specific absolute paths (`/home/...`).

## 6. Benchmarks & Automation Scripts (`benchmarks/`, `scripts/`, `.github/`)
- **Benchmark fairness:** Benchmarks must remain `1T`, strict IEEE-754 (`-ffp-contract=off` / equivalent), and parity-gated against live PyTorch/NumPy.
- **Automation safety:** Changes to `scripts/verify_release.sh`, `scripts/ship_pr.sh`, `scripts/check_pr_protocol.py`, or `.github/workflows/` must preserve fail-closed behavior and `set -euo pipefail`.
