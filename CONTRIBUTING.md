# Contributing to BloodSpark

Thanks for helping. BloodSpark is a pre-`1.0` tensor, autograd, and neural network library written in pure Blood. This guide covers setup, where to start, what can go straight to a PR, and how changes are verified. Milestones and priorities live in the [roadmap](./docs/roadmap.md) and the [README Status table](./README.md#status), not here.

## Prerequisites

- [Blood `0.0.23`](https://blood-lang.org) (`blood -V` should report it) and Clang 16+
- Optional, only for comparison benchmarks: Python 3 (`numpy`, `torch`) and Rust (`cargo`). Set up the benchmark environment once:

  ```sh
  python3 -m venv benchmarks/.venv && benchmarks/.venv/bin/pip install numpy torch
  ```

  See [`benchmarks/README.md`](./benchmarks/README.md) for the full suites.

The pinned Blood version is kept in sync across CI and docs and checked by `python3 scripts/check_toolchain_sync.py`.

## Where to Start

- **Roadmap:** [`docs/roadmap.md`](./docs/roadmap.md) is the single source of truth for milestones and planned work.
- **Issues:** pick an open issue labeled [`good first issue`](https://github.com/gl00mt1t4n/bloodspark/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or [`help wanted`](https://github.com/gl00mt1t4n/bloodspark/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).
- **Coverage gaps:** [`docs/COVERAGE.md`](./docs/COVERAGE.md) lists every PyTorch op's status and its missing kwargs.

## Scope & Maintainer Boundaries

| Change | Where to start |
| :--- | :--- |
| Bug fixes, semantic-trap fixes, kernel speedups, parity or edge-case tests on shipped modules | Open a PR directly |
| New features, new ops or layers, public API additions | Open a [Question / RFC](https://github.com/gl00mt1t4n/bloodspark/issues/new?template=question_or_rfc.md) or [Feature Request](https://github.com/gl00mt1t4n/bloodspark/issues/new?template=feature_request.md) issue first |
| Blood toolchain bumps, package version bumps, `release-please` config changes | Maintainer-only |

Maintainer-owned paths are listed in [`.github/CODEOWNERS`](./.github/CODEOWNERS). Contributions that touch them will be reviewed by the maintainer.

## Fast Dev Loop

```sh
./scripts/verify_release.sh --fast   # quick preflight: static checks and debug tests, stops after [4/7]
./scripts/verify_release.sh          # full 7-step release gate; must pass before a PR
```

If you touch compute or memory kernels under `src/ops/` or `src/autograd/`, also run:

```sh
benchmarks/.venv/bin/python benchmarks/run.py ops mlp_step            # 1T benchmark numbers
benchmarks/.venv/bin/python scripts/parity/diff_pytorch.py            # live PyTorch/NumPy parity
```

## Adding or Optimizing an Op in 5 Steps

1. **Implement** the kernel or layer in `src/<subsys>/` (`src/ops/`, `src/autograd/`, `src/nn/`, and so on). Keep tensor math and autograd free of host capabilities.
2. **Expose** public functions through the root API in `lib.blood` as thin `bloodspark.*` wrappers.
3. **Test** under `tests/{unit,api,integration,parity,invariants}/`. Module unit tests go in `tests/unit/<subsys>/*_tests.blood`. Kernels need `NaN` and error-path tests and parity against PyTorch/NumPy (`<= 1e-5` for `f32`, `<= 1e-12` for `f64`).
4. **Register** public functions in `tests/invariants/manifest.blood`, then regenerate the snapshot with `python3 scripts/check_api_golden.py --update` and the API reference with `python3 scripts/gen_api_docs.py --update`, reviewing the diffs in `tests/invariants/api.golden` and [`docs/api-reference.md`](./docs/api-reference.md). Update the matching row in [`docs/COVERAGE.md`](./docs/COVERAGE.md) and confirm it with `python3 scripts/check_coverage.py`.
5. **Record** a concise entry at the top of [`docs/handbook/ENGINEERING_LOG.md`](./docs/handbook/ENGINEERING_LOG.md). The [Change Playbook](./docs/handbook/CHANGE_PLAYBOOK.md) lists everything else a change must update.

Hard invariants, checked in review and by the release gate:

- Hot paths (forward, backward, optimizer step) are `@budget(max_heap_allocs: 0)` on a warmed `StoragePool`, `Tape`, and `GradStore`.
- No `verify` or `std.dbg` inside `lib.blood` or `src/`. All tests live under `tests/`.
- Pure tensor math and autograd take zero host capabilities. Only I/O and RNG request `std.sys.Fs` or `std.sys.Random`.

The full list and rationale are in [`AGENTS.md`](./AGENTS.md).

## Pull Requests

- Use a [Conventional Commits](https://www.conventionalcommits.org) title, for example `fix(autograd): ...` or `docs: ...`. CI validates it.
- Fill in the PR template checklist.
- Any PR that modifies `src/`, `lib.blood`, or `formal/` must add an `ENGINEERING_LOG.md` entry, enforced by `scripts/check_pr_protocol.py`. Hard-to-reverse architecture decisions also need an ADR in [`docs/adr/`](./docs/adr/README.md).
- Do not edit `CHANGELOG.md` by hand. Release Please generates it from commits.

## AI-Assisted Contributions

AI-assisted contributions are welcome. Point your agent at [`AGENTS.md`](./AGENTS.md), disclose the assistance in the PR description, run the release gate yourself, and review your own diff before requesting review. You are responsible for every line you submit.

## Community

Follow the [Code of Conduct](./CODE_OF_CONDUCT.md). Report security issues privately as described in [SECURITY.md](./SECURITY.md); do not open a public issue for them.
