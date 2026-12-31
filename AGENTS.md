# AGENTS.md

Instructions for coding agents working in **BloodSpark**.

## Toolchain & Commands

- **Toolchain:** [Blood `0.0.23`](https://github.com/anomalyco/blood) (`blood -V`) and Clang 16+. Runtime code is 100% pure Blood (zero Python, C, or FFI dependencies).
- **Fast preflight (run by `worker` before handoff; fail-fast golden/coverage/hygiene/lint + debug tests):** `./scripts/verify_release.sh --fast`
- **Full release verification gate (CI runs this automatically; pass `--full-local-gate` to `ship_pr.sh` to run locally):** `./scripts/verify_release.sh`
- **Benchmarks (`1T`, strict IEEE-754):**
  ```sh
  benchmarks/.venv/bin/python benchmarks/run.py ops mlp_step
  ```
- **Live PyTorch parity diff:** `benchmarks/.venv/bin/python scripts/parity/diff_pytorch.py`
- **Ship PR (owner-only auto-merge):** Never push directly to `main`. Commit on a branch and run `./scripts/ship_pr.sh "<type>(<scope>): <description>"` (runs `verify_release.sh --fast` automatically — do not run `verify_release.sh` twice before calling it; pass `--full-local-gate` for local release builds, opens/updates the PR, waits event-driven for Sourcery triage, arms owner-only `--auto --squash --delete-branch`, and watches required CI).

## Codebase Map

- `lib.blood` — flat root public API (`bloodspark.*`)
- `src/core/` — strided `Layout`, generational `StoragePool` arena, `Tensor` views, `SeededRandom`
- `src/ops/` — `std.simd` AVX2 compute kernels (`elemwise`, `unary`, `reduce`, `activation`, `matmul`)
- `src/autograd/` — reverse-mode `Tape`, `GradStore`, VJPs, and `f64` finite-difference `gradcheck`
- `src/nn/` — `Linear`, losses (`mse_loss`, `l1_loss`, `huber_loss`, `smooth_l1_loss`, `cross_entropy_indices`), `Sgd` & `AdamW`
- `src/io/` — atomic SHA-256 `BSPK` v1 binary checkpoints
- `tests/` (`unit/`, `api/`, `integration/`, `invariants/`, `language/`, `parity/`) — module unit tests (`tests/unit/<subsys>/*_tests.blood`), PyTorch/NumPy parity, `pkg/verify` property, and integration tests

## Hard Invariants

1. **Zero-allocation hot paths:** Forward ops, backward passes, and optimizer steps must remain `@budget(max_heap_allocs: 0)` on a warmed `StoragePool`, `Tape`, and `GradStore` using `pool_mark` / `pool_reset`. Zero-copy views (`transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, `squeeze`) must never copy storage.
2. **External `.Git` consumer rule:** Downstream packages consume BloodSpark via `.Git` (`caps: [.Fs, .Random]`). Blood skips `test_deps` (`verify`) for external dependencies and rejects `std.dbg` inside non-test library files (`dbg_in_external`). **Never** put `test` blocks using `verify` or `std.dbg` inside `lib.blood` or `src/`; place all tests under `tests/` (`tests/unit/<subsys>/*_tests.blood` for module unit tests).
3. **Explicit capabilities & typed errors:** Pure tensor math and autograd must take **no** host capabilities (`std.sys.Fs`, `std.sys.Stdio`, `std.sys.Random`). Propagate typed failure structs (`fails { ... }`) with zero silent catch-all arms (`lint[silent_catch]`; `blood lint` must report `0` findings).
4. **Numerical parity:** New or modified kernels must match PyTorch/NumPy (`<= 1e-5` for `f32`, `<= 1e-12` for `f64`) and pass `f64` central finite-difference gradient checks (`src/autograd/gradcheck.blood`).
5. **Public API manifest:** Every `pub fn` exported in `lib.blood` must be registered in `tests/invariants/manifest.blood` and called through `bloodspark.*` in `tests/` (enforced automatically by `blood test`).

## Engineering Handbook

- Before editing APIs, kernels, tests, or toolchains, follow [`docs/handbook/CHANGE_PLAYBOOK.md`](./docs/handbook/CHANGE_PLAYBOOK.md) ("if you change X, update Y").
- Append a concise entry at the top of [`docs/handbook/ENGINEERING_LOG.md`](./docs/handbook/ENGINEERING_LOG.md) for any PR modifying `src/`, `lib.blood`, or `formal/` (enforced mechanically by `scripts/check_pr_protocol.py` in CI and `scripts/ship_pr.sh`).
- For major, hard-to-reverse architectural decisions (e.g. arena/storage model, threading/backend seams, checkpoint format), add an ADR under [`docs/adr/`](./docs/adr/README.md) (enforced mechanically by `scripts/check_pr_protocol.py` inside CI and `scripts/ship_pr.sh`).
- Automated PR review rules live in [`SOURCERY.md`](./SOURCERY.md) (configured via `.sourcery.yaml`), backed by CI checks for PR protocol (`scripts/check_pr_protocol.py`), toolchain sync (`scripts/check_toolchain_sync.py`), and formal verification (Z3 layout SMT + Quint state-machine specs).
- Every coding subagent's `# Acceptance` contract must verify `docs/handbook/CHANGE_PLAYBOOK.md` and explicitly report `ENGINEERING_LOG` / `ADR` / `api.golden` status before returning.
