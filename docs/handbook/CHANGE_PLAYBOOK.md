# Change Playbook ("If You Change X, Update Y")

Use this checklist before opening any PR so manifests, golden snapshots, parity harnesses, benchmarks, and docs never drift out of sync.

---

## Quick Decision Matrix

| If you change... | You MUST also update / run... |
| :--- | :--- |
| A `pub fn` in `lib.blood` | `tests/invariants/manifest.blood`, its referenced test file in `tests/`, `tests/invariants/api.golden` (`--update`), `docs/api-reference.md` (`python3 scripts/gen_api_docs.py --update`), `docs/COVERAGE.md` (verified by `scripts/check_coverage.py`), and `var_<name>` if `diff: true` |
| A `pub fn` in `src/**/*.blood` | `tests/invariants/api.golden` (`--update`) — or make it `priv fn` if internal-only; `tests/unit/<subsys>/*_tests.blood` |
| A math op / kernel in `src/ops/` | SIMD + strided paths, IEEE-754 `NaN` tests, `scripts/parity/diff_pytorch.py` (+ `runner.blood`), `f64` `gradcheck`, `tests/invariants/` op laws, `1T` benchmarks |
| Autograd, `nn`, or `io` (`src/{autograd,nn,io}/`) | `tests/unit/<subsys>/*_tests.blood`, `@budget(max_heap_allocs: 0)` check, `BSPK` round-trip tests (if `io`), `examples/` smoke check |
| Test files (`tests/`) | `tests/invariants/manifest.blood` (`test_file` paths if moved/renamed), `src/README.md` or `README.md` if directory layout changes |
| Scripts, benchmarks, or docs | Relevant index (`docs/handbook/README.md`, `benchmarks/README.md`, `docs/adr/README.md`, `workspace.blood` if new Blood package) |
| Blood toolchain version | `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `scripts/verify_release.sh`, `README.md`, `CONTRIBUTING.md`, `AGENTS.md`, `benchmarks/README.md`, `docs/handbook/ARCHITECTURE.md`, `docs/handbook/GOVERNANCE.md` (verified by `scripts/check_toolchain_sync.py`) |
| Architecture / core invariant | New ADR in `docs/adr/NNNN-slug.md` + `docs/adr/README.md` + `docs/handbook/README.md` / `ARCHITECTURE.md` |
| Any notable PR | Append an entry at the top of `docs/handbook/ENGINEERING_LOG.md` (`CHANGELOG.md` is auto-managed by Release Please from Conventional Commits) |
| Active milestone or priority change | Update `docs/roadmap.md` (SSOT) and the `README.md` Status table; keep `CONTRIBUTING.md` timeless (no sprint status) |

---

## Detailed Checklists

### 1. Adding, Modifying, or Deleting a `pub fn` (`src/` or `lib.blood`)
1. **Decide visibility first:** Does external code need to call this function?
   - If **internal helper only**, declare it `priv fn` so it stays out of the public API surface.
   - If **part of the root public API**, add/update the thin forwarding wrapper in [`lib.blood`](../../lib.blood).
2. **Update the API manifest (when `lib.blood` changes):**
   - Add, update, or remove the `ApiEntry` in [`tests/invariants/manifest.blood`](../../tests/invariants/manifest.blood) with accurate `category`, `test_file`, `tier`, and `diff`. Note that `tier` cannot be `.InternalUnit` (rejected by `tests/invariants/api_manifest_tests.blood`).
   - If `diff: true`, also expose and register `var_<name>` in `lib.blood` and `manifest.blood`.
   - Ensure `test_file` (typically under `tests/api/` or `tests/integration/`) directly calls `bloodspark.<name>(...)` outside comments; `tests/invariants/api_manifest_tests.blood` enforces this on every `blood test`.
3. **Add unit tests:** Place module unit tests in `tests/unit/<subsys>/*_tests.blood` (never inline `verify` or `std.dbg` in `lib.blood` or `src/**/*.blood`).
4. **Regenerate the golden snapshot and API reference:**
   ```sh
   python3 scripts/check_api_golden.py --update
   python3 scripts/gen_api_docs.py --update
   ```
   `scripts/check_api_golden.py` scans column-0 `pub fn ` declarations across `lib.blood` and non-`*_tests.blood` files under `src/`. Review the diffs in [`tests/invariants/api.golden`](../../tests/invariants/api.golden) and [`docs/api-reference.md`](../../docs/api-reference.md) to confirm only intended signature changes appear.

### 2. Adding or Modifying a Math Op or Kernel (`src/ops/`)
1. **Both execution paths:** Ensure contiguous SIMD (`std.simd` AVX2) and general strided/broadcast paths produce identical results for both `f32` and `f64`.
2. **IEEE-754 `NaN` & error contracts:**
   - Propagate `NaN` in value ops (never drop `NaN` in SIMD `min`/`max`/clamp lanes).
   - Return typed `fails { ... }` errors for structural/domain violations (see [ADR 0003](../adr/0003-strict-typed-errors-over-silent-nan.md)).
   - Add explicit `NaN` and error-path tests in `tests/unit/ops/*_tests.blood`.
3. **Live PyTorch differential parity:**
   - Wire new ops into [`scripts/parity/runner.blood`](../../scripts/parity/runner.blood) and [`scripts/parity/diff_pytorch.py`](../../scripts/parity/diff_pytorch.py) (`ALL_OPS`).
   - Run `benchmarks/.venv/bin/python scripts/parity/diff_pytorch.py` and verify `<= 1e-5` (`f32`) and `<= 1e-12` (`f64`).
   - Only record an entry in `EXPECTED_DIFFS` for intentional, ADR-backed contract divergences (never to mask a numerical bug).
4. **Autograd & op-law invariants:**
   - If differentiable, implement the VJP in `src/autograd/`, export `var_<name>` in `lib.blood`, and verify with `f64` central finite-difference `gradcheck` (`src/autograd/gradcheck.blood`).
   - Add algebraic/property law checks in `tests/invariants/` (e.g., `unary_laws_tests.blood`) when applicable.
5. **Benchmarks (`1T`):**
   - Run `benchmarks/.venv/bin/python benchmarks/run.py ops mlp_step` and include the `1T` latency delta and `max_abs_diff` in the PR description.

### 3. Modifying Autograd, `nn`, or `io` (`src/autograd/`, `src/nn/`, `src/io/`)
1. **Zero-allocation budget:** Verify steady-state forward + backward + optimizer step remains `@budget(max_heap_allocs: 0)` inside `pool_mark` / `pool_reset` (checked by `examples/regression.blood`, `tests/integration/`, and `verify_release.sh` `[4/7]`).
2. **Weight-tying & views:** When editing `src/autograd/`, verify multi-use leaf gradient accumulation and non-contiguous view VJPs in `tests/unit/autograd/*_tests.blood` and `tests/integration/autograd_tests.blood`. Keep zero-copy view ops (`var_transpose`, `var_permute`, `var_slice`, `var_broadcast_to`, `var_unsqueeze`, `var_squeeze`) free of `StoragePool` parameters so zero-allocation/zero-mutation stays type-enforced.
3. **Checkpoint compatibility (`src/io/checkpoint.blood`):**
   - Preserve `BSPK` v1 binary compatibility and SHA-256 integrity checks.
   - Verify full `train -> save -> reload -> bit-exact resume` in `tests/unit/io/checkpoint_tests.blood`, `tests/integration/checkpoint_tests.blood`, and `examples/examples_tests.blood`.
   - Keep `needs { std.sys.Fs }` strictly inside `src/io/` and never leak it into `src/core/`, `src/ops/`, `src/autograd/`, or `src/nn/`.

### 4. Adding or Moving Tests, Scripts, Benchmarks, or Docs
1. **Moving/renaming a test file:** Update any matching `test_file` paths in [`tests/invariants/manifest.blood`](../../tests/invariants/manifest.blood) and verify `blood test` passes.
2. **Adding a new Blood workspace package** (under `examples/`, `benchmarks/`, or `scripts/`): Register it in [`workspace.blood`](../../workspace.blood).
3. **Adding/renaming scripts, benchmarks, or docs:** Update the relevant index:
   - Handbook docs: [`docs/handbook/README.md`](./README.md)
   - ADRs: [`docs/adr/README.md`](../adr/README.md)
   - Automated review rules & ignore config: [`SOURCERY.md`](../../SOURCERY.md) / [`.sourcery.yaml`](../../.sourcery.yaml)
   - Benchmarks: [`benchmarks/README.md`](../../benchmarks/README.md)
   - Examples: [`examples/README.md`](../../examples/README.md)
   - Top-level layout: [`README.md`](../../README.md)
4. **Public repo hygiene:** Never introduce private filesystem paths or untracked local workflow filenames in tracked docs or scripts (`verify_release.sh` `[7/7]` rejects them).

### 5. Upgrading the Blood Toolchain Version
When bumping Blood (e.g., `0.0.23` → `0.0.24`):
1. Update the pinned Blood version and download URL in:
   - [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) (job name `Verify (Blood X.Y.Z)` + install URL)
   - [`.github/workflows/release.yml`](../../.github/workflows/release.yml)
2. Update GitHub `main` branch protection required check name to match the new `Verify (Blood X.Y.Z)` job name.
3. Update version references in:
   - [`README.md`](../../README.md) (badge + Get started)
   - [`CONTRIBUTING.md`](../../CONTRIBUTING.md)
   - [`AGENTS.md`](../../AGENTS.md)
   - [`benchmarks/README.md`](../../benchmarks/README.md)
   - [`docs/handbook/ARCHITECTURE.md`](./ARCHITECTURE.md) and [`docs/handbook/GOVERNANCE.md`](./GOVERNANCE.md)
4. Run `python3 scripts/check_toolchain_sync.py` and `./scripts/verify_release.sh` end-to-end on the new compiler and confirm `0` lint findings, all release tests pass, and `.Git` consumer smoke passes.
5. Append the upgrade outcome to [`docs/handbook/ENGINEERING_LOG.md`](./ENGINEERING_LOG.md) (`CHANGELOG.md` is auto-managed by Release Please from Conventional Commits; do not edit it manually).

### 6. Making an Architectural Decision
1. Create `docs/adr/NNNN-short-kebab-title.md` using the template in [`docs/adr/README.md`](../adr/README.md).
2. If superseding an existing decision, keep the old ADR immutable except updating its `Status:` line to `Superseded by NNNN`.
3. Add the new row to the index table in [`docs/adr/README.md`](../adr/README.md) and [`docs/handbook/README.md`](./README.md).

### 7. Closing Out Any Notable PR
1. Append a concise entry at the **top** of [`docs/handbook/ENGINEERING_LOG.md`](./ENGINEERING_LOG.md) under `## Log` (required for any PR modifying `src/`, `lib.blood`, or `formal/`). Do **not** edit `CHANGELOG.md` manually — Release Please manages it automatically from Conventional Commits.
2. Run the full release gate before pushing:
   ```sh
   ./scripts/verify_release.sh
   ```
