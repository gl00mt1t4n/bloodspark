# BloodSpark Engineering Handbook

Start here to navigate the BloodSpark repository, understand its architecture and invariants, follow the change checklist, and work within our engineering governance.

## Handbook Contents

| Document | Purpose |
| :--- | :--- |
| [`README.md`](./README.md) | Master navigation index, directory map, registries, and canonical command sheet (this file) |
| [`ARCHITECTURE.md`](./ARCHITECTURE.md) | Subsystem map, tensor/autograd/optimizer dataflow, and hard engineering invariants |
| [`CHANGE_PLAYBOOK.md`](./CHANGE_PLAYBOOK.md) | Exhaustive "if you change X, also update Y" matrix covering APIs, kernels, tests, toolchains, and docs |
| [`GOVERNANCE.md`](./GOVERNANCE.md) | Issues, branch/PR workflow, `main` branch protection, `CODEOWNERS`, Conventional Commits, ADRs, CI/CD, and release gate |
| [`ENGINEERING_LOG.md`](./ENGINEERING_LOG.md) | Append-only engineering log recording notable technical milestones, decisions, and system changes |

## Repository Map

| Path | Role | Index / Entry |
| :--- | :--- | :--- |
| `lib.blood` | Flat root public API (`bloodspark.*` forwarding `pub fn`s) | [`../../lib.blood`](../../lib.blood) |
| `src/` | Pure-Blood runtime library (`core/`, `ops/`, `autograd/`, `nn/`, `io/`) | [`../../src/README.md`](../../src/README.md) |
| `tests/` | Cross-module suites (`api/`, `integration/`, `invariants/`, `language/`, `parity/`) | [`../../tests/invariants/manifest.blood`](../../tests/invariants/manifest.blood) |
| `examples/` | Standalone runnable pure-Blood programs (`regression`, `mnist`, `vit_mnist`, `tiny_gpt`) | [`../../examples/README.md`](../../examples/README.md) |
| `benchmarks/` | Reproducible `1T` & end-to-end benchmarks (Blood, C, Rust, `candle`, NumPy, PyTorch) | [`../../benchmarks/README.md`](../../benchmarks/README.md) |
| `scripts/` | Release gate (`verify_release.sh`), API golden check, PyTorch coverage check (`check_coverage.py`), live PyTorch differential harness | [`../../scripts/verify_release.sh`](../../scripts/verify_release.sh) |
| `docs/` | User docs ([`README.md`](../README.md), [`getting-started.md`](../getting-started.md), [`api-reference.md`](../api-reference.md)), Engineering Handbook (`handbook/`), ADRs (`adr/`), PyTorch coverage ledger ([`COVERAGE.md`](../COVERAGE.md)), roadmap | [`../README.md`](../README.md) |
| `.github/` | CI/release workflows, `CODEOWNERS`, issue & PR templates | [`../../.github/CODEOWNERS`](../../.github/CODEOWNERS) |

## Architecture Decision Records (`docs/adr/`)

Index: [`../adr/README.md`](../adr/README.md)

| ID | Decision | Status |
| :--- | :--- | :--- |
| [`0001`](../adr/0001-generational-storage-pool-arena.md) | Generational `StoragePool` arena and zero-allocation hot paths | Accepted |
| [`0002`](../adr/0002-pure-blood-zero-ffi-runtime.md) | Pure Blood, zero-FFI runtime with explicit capabilities | Accepted |
| [`0003`](../adr/0003-strict-typed-errors-over-silent-nan.md) | IEEE-754 `NaN` propagation with strict typed errors on invalid reductions | Accepted |
| [`0004`](../adr/0004-flat-root-api-and-manifest-enforcement.md) | Flat `bloodspark.*` root API with manifest and golden-file enforcement | Accepted |
| [`0005`](../adr/0005-epoch-guarded-storage-marks-and-tape-vars.md) | Epoch-guarded `StorageMark` and `Var` handles | Accepted |
| [`0006`](../adr/0006-sdpa-tape-side-store-and-logsumexp.md) | SDPA tape nodes with a tape-owned side store and saved logsumexp | Accepted |

## Registries, Manifests & Golden Files

| File | Enforced By | What It Tracks |
| :--- | :--- | :--- |
| [`tests/invariants/manifest.blood`](../../tests/invariants/manifest.blood) | `blood test` (`api_manifest_tests.blood`) | Every `pub fn` in `lib.blood`, its category, test file wiring, tier, and `diff` (`var_<name>`) symmetry |
| [`tests/invariants/api.golden`](../../tests/invariants/api.golden) | `scripts/check_api_golden.py` & `verify_release.sh` `[1/7]` | Normalized signatures of all `pub fn`s across `lib.blood` and non-test `src/**/*.blood` |
| [`package.blood`](../../package.blood) & [`package.lock`](../../package.lock) | `blood pkg` / `blood check` | Package version and `test_deps` (`verify`) |
| [`workspace.blood`](../../workspace.blood) | `blood` workspace commands | Workspace members (`.`, `benchmarks/blood`, `benchmarks/neural_shaders`, `examples`, `scripts/parity`) |
| [`.github/CODEOWNERS`](../../.github/CODEOWNERS) | GitHub PR review routing | Ownership of public API, invariants, governance, CI, ADRs, and handbook |
| [`CHANGELOG.md`](../../CHANGELOG.md) | Maintainer release checklist | User-facing release history (pre-`1.0` SemVer) |

## Canonical Command Sheet

```sh
# Fast inner loop (typecheck + lint + tests)
blood check && blood lint && blood test

# Release-mode test suite
blood test --release

# Full 7-step deterministic release gate (required before every PR)
./scripts/verify_release.sh
# Optional flags: --with-bench (also runs mlp_step micro-benchmark),
# --skip-hygiene (skips step [3/7] for pre-untrack local runs)

# Verify or regenerate the public API golden snapshot
python3 scripts/check_api_golden.py
python3 scripts/check_api_golden.py --update
python3 scripts/check_coverage.py

# Live PyTorch differential parity harness (26 core ops, f32 + f64)
benchmarks/.venv/bin/python scripts/parity/diff_pytorch.py
# Optional flags: --report-only, --op exp,softmax (subset filter)

# Single-threaded (1T) strict IEEE-754 micro-benchmarks
benchmarks/.venv/bin/python benchmarks/run.py ops mlp_step

# Runnable example smoke check
blood run bloodspark_examples.regression.main --release
```

Set `BLOOD_BIN=/path/to/blood` to override the default `~/.blood/bin/blood` path across `verify_release.sh`, `diff_pytorch.py`, and benchmark runners.
