# BloodSpark — Sourcery PR Review Rules

Authoritative review checklist for `sourcery-ai[bot]` on BloodSpark pull requests. Focus on **correctness, security, memory/invariant safety, numerical fidelity, and governance compliance** — skip cosmetic style nitpicks.

## 1. Security & Supply-Chain Hygiene
- **Security review:** Flag injection vectors (shell/command/path traversal), access-control or authentication weaknesses, hardcoded credentials or secret exposure, and risky dependency or lockfile changes (`package.lock`, `benchmarks/candle/Cargo.lock`, `.github/workflows/`).
- **Governance protection:** Governance and review files (`.sourcery.yaml`, `SOURCERY.md`, `scripts/check_pr_protocol.py`, `scripts/verify_release.sh`, `.github/`) are `CODEOWNERS`-protected (`@gl00mt1t4n`) and must not be weakened or bypassed in PRs.
- **Public repo hygiene:** Preserve `LICENSE` and never commit local-only files, secrets, or machine-specific absolute paths (`/home/...`).

## 2. Core & Memory Invariants (`src/core/`, `src/autograd/`, `src/nn/`)
- **Zero-allocation hot paths:** On a warmed `StoragePool`, `Tape`, and `GradStore` inside `pool_mark` / `pool_reset`, forward ops, backward passes, and optimizer steps must remain `@budget(max_heap_allocs: 0)`. Flag any new heap allocation (`Vec.new`, unbounded `.push`, dynamic allocation) on hot paths.
- **Zero-copy views:** Tensor views (`transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, `squeeze`) and zero-copy autograd views (`var_transpose`, `var_permute`, `var_slice`, `var_broadcast_to`, `var_unsqueeze`, `var_squeeze`) must never copy backing storage; zero-copy autograd views take no `StoragePool`.
- **Generational & bounds safety:** Every `StorageId`, `StorageMark`, `Tape`/`Var`, and `GradStore` lookup in `src/core/storage.blood` and `src/autograd/tape.blood` must enforce `epoch`/`gen` checks. Flag unchecked `u64` index/stride arithmetic in `src/core/layout.blood`.

## 3. External `.Git` Consumer Hygiene & Capabilities (`lib.blood`, `src/`)
- **No `verify` or `std.dbg` in library files:** Downstream `.Git` consumers compile BloodSpark with `caps: [.Fs, .Random]` and skip `test_deps`. Flag any `test` block using `verify` or `std.dbg` inside `lib.blood` or any non-`*_tests.blood` file under `src/`. All tests belong in sibling `*_tests.blood` files or `tests/`.
- **Explicit capabilities & typed errors:** Pure tensor math and autograd take **no** host capabilities (`std.sys.Fs`, `std.sys.Stdio`, `std.sys.Random`), except APIs that inherently require randomness (random tensor constructors / layer initializers). `needs { std.sys.Fs }` is confined to `src/io/`, and `src/nn/` takes no host capabilities. Propagate typed `fails { ... }` errors with zero silent catch-all arms (`lint[silent_catch]`; `blood lint` must report `0` findings).

## 4. Numerical Fidelity, Serialization & Testing (`src/ops/`, `src/io/`, `tests/`, `scripts/parity/`)
- **IEEE-754 `NaN` propagation:** Flag SIMD `min`/`max`/clamp lanes or strided loops that silently drop `NaN`.
- **Parity & gradcheck:** New or modified ops in `src/ops/` must cover both contiguous SIMD and strided paths (`f32` `<= 1e-5`, `f64` `<= 1e-12`), `f64` finite-difference gradcheck, `pkg/verify` op-laws, and live PyTorch parity in `scripts/parity/runner.blood` + `ALL_OPS` in `scripts/parity/diff_pytorch.py` (`EXPECTED_DIFFS` is reserved for ADR-backed intentional divergences).
- **Checkpoints (`src/io/`):** Preserve `BSPK` v1 binary format, SHA-256 integrity verification, atomic writes, and bit-exact `train -> save -> reload -> resume` determinism.
- **Public API manifest & golden snapshot:** Any `pub fn` added/modified/removed in `lib.blood` must update `tests/invariants/manifest.blood` and `tests/invariants/api.golden`; any `pub fn` in `src/**/*.blood` must update `tests/invariants/api.golden` (or be `priv fn` if internal).

## 5. Formal Verification Spec-Code Sync (`scripts/formal/`, `formal/`)
- **Layout SMT sync:** Changes to `src/core/layout.blood` indexing, slicing, or broadcasting must stay in sync with `scripts/formal/verify_layout_z3.py`.
- **State-machine sync:** Changes to `src/core/storage.blood` or `src/autograd/tape.blood` lifecycle transitions must stay in sync with `formal/storage_pool.qnt` and `formal/tape.qnt`.

## 6. Governance, Docs, Packaging & Versioning
- **Engineering log:** Any PR modifying `src/`, `lib.blood`, or `formal/` must append a concise entry at the top of `docs/handbook/ENGINEERING_LOG.md` (enforced mechanically by `scripts/check_pr_protocol.py` in CI and `scripts/ship_pr.sh`).
- **ADRs:** Any PR changing load-bearing core invariants (`storage.blood`, `layout.blood`, `tape.blood`, `src/io/`, threading/backend seams) must add/update a numbered ADR (`docs/adr/NNNN-*.md`, not just `docs/adr/README.md`) plus `docs/adr/README.md` (and `docs/handbook/README.md` / `docs/handbook/ARCHITECTURE.md` where applicable), or include an explicit `ADR-Exempt: <reason>` **commit-message trailer** (not PR body).
- **Changelog:** `CHANGELOG.md` is **auto-managed by Release Please** from Conventional Commits — **do NOT flag missing manual `CHANGELOG.md` edits**.
- **Version sync & toolchain pinning:** `package.blood` version must match `lib.blood` (`scripts/check_version_sync.py`). Blood toolchain version bumps must stay synchronized across `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `scripts/verify_release.sh`, `README.md`, `CONTRIBUTING.md`, `AGENTS.md`, `benchmarks/README.md`, `docs/handbook/ARCHITECTURE.md`, `docs/handbook/GOVERNANCE.md`, and required CI check `Verify (Blood 0.0.23)` (enforced mechanically by `scripts/check_toolchain_sync.py`).

## 7. Benchmarks & Automation Scripts (`benchmarks/`, `scripts/`, `.github/`)
- **Benchmark fairness:** Benchmarks must remain `1T`, strict IEEE-754 (`-ffp-contract=off` / equivalent), and parity-gated against live PyTorch/NumPy.
- **Verification & automation safety:** Shell scripts (`scripts/verify_release.sh`, `scripts/ship_pr.sh`, etc.) must preserve `set -euo pipefail` and the 7/7 `./scripts/verify_release.sh` gate (including `0` `blood lint` findings). Python scripts (e.g., `scripts/check_pr_protocol.py`) must preserve fail-closed non-zero exit codes with zero silent gate bypasses.
